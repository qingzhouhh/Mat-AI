"""PDF document parsing tools for the materials agent.

This is the local fallback path. It preserves page provenance, extracted text,
embedded figures, image hashes, and bounding boxes. It does not claim to detect
subfigures or extract curves by itself.
"""
# ##20261211 qing.zhou [OFFICIAL-DIFF] [PROJECT-ONLY]
# 官方 PDF 链依赖 MinerU + subfigure YOLO。本模块增加 PyMuPDF/Docling/MinerU
# 可选后端、caption 门禁、Axis YOLO panel routing、复核队列和 ZIP artifact；
# 缺失官方权重时必须明确标记为 alternative/degraded。
from __future__ import annotations

import base64
import csv
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import pymupdf

from agent.chart_analyzer import (
    analyze_chart,
    infer_chart_family_from_text,
    normalize_chart_family,
)
from agent.retriever import search as bm25_search
from mcp_servers._compat import make_server, register_tools, run_stdio
from mcp_servers.curve_overlay_utils import (
    curve_overlay_pixel_points,
    overlay_colors_for_classes,
)
from mcp_servers.pdf_panel_geometry import select_plot_panel_boxes_from_path

ROOT = Path(__file__).resolve().parents[1]
CAPTION_RE = re.compile(
    r"^\s*(?:Fig(?:ure)?\.?|FIGURE|图)\s*([A-Za-z]?\d+[A-Za-z]?)\s*[.:：]?",
    re.IGNORECASE,
)
AXIS_CHECKPOINT = Path(
    os.environ.get(
        "MATCURVS_AXIS_CHECKPOINT",
        str(ROOT / "models" / "axisLine.pt"),
    )
)
DEGRADATION_REASON_RE = re.compile(r"^[a-z][a-z0-9_.:-]{1,79}$")
DOCLING_BIN = Path(
    os.environ.get(
        "DOCLING_BIN",
        str(ROOT / ".venv-docling" / "bin" / "docling"),
    )
)
MINERU_BIN = Path(
    os.environ.get(
        "MINERU_BIN",
        str(ROOT / ".venv-mineru" / "bin" / "mineru"),
    )
)
_PANEL_VLM_LOCK = threading.Lock()
_PROGRESS_LOCK = threading.Lock()
_PDF_CURVE_SEMAPHORE = threading.Semaphore(2)
_MATCURVS_CALLABLE_CACHE: dict[str, Any] = {}


def _matcurvs_callable(name: str):
    """Resolve a MatCurvs tool through the shared registry/transport.

    ##20261219 qing.zhou [PROJECT-ONLY] [DECOUPLING] [STABILITY]
    PDF MCP 与 MatCurvs 是独立进程/领域服务。直接 import matcurvs_tool 会让
    document MCP 自己常驻 foreground/VLM CUDA 缓存，既破坏服务解耦，也在
    共享 GPU 上重复占用数 GiB。`auto` 模式优先走 MatCurvs MCP HTTP；只有
    显式 inprocess 或 HTTP 不可用的 standalone stdio 场景才进程内回退。
    """
    cached = _MATCURVS_CALLABLE_CACHE.get(name)
    if cached is not None:
        return cached
    from agent.tool_registry import load_callable_tools

    tools = load_callable_tools()
    if name not in tools:
        raise KeyError(f"MatCurvs registry tool not found: {name}")
    tool = tools[name]

    def invoke(**kwargs: Any) -> dict[str, Any]:
        result = tool(**kwargs)
        if isinstance(result, dict):
            return result
        dump = getattr(result, "model_dump", None)
        if callable(dump):
            return dump(mode="json")
        raise TypeError(
            f"MatCurvs tool {name} returned unsupported result: "
            f"{type(result).__name__}"
        )

    _MATCURVS_CALLABLE_CACHE[name] = invoke
    return invoke


def _write_workflow_progress(
    progress_file: str | None,
    *,
    stage: str,
    progress: float,
    detail: str = "",
    figures_completed: int = 0,
    figures_total: int = 0,
    panels_completed: int = 0,
    panels_total: int = 0,
) -> None:
    if not progress_file:
        return
    path = Path(progress_file)
    payload = {
        "stage": stage,
        "progress": round(max(0.0, min(0.99, progress)), 4),
        "detail": detail,
        "figures_completed": figures_completed,
        "figures_total": figures_total,
        "panels_completed": panels_completed,
        "panels_total": panels_total,
        "updated_at": time.time(),
    }
    with _PROGRESS_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary.replace(path)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json_default(value):
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return str(value)


def _collect_degradation_reasons(*values: Any) -> list[str]:
    """Flatten machine-readable degradation codes without losing panel detail."""
    reasons: list[str] = []
    for value in values:
        if isinstance(value, dict):
            values_to_scan = [value.get("degradation_reasons")]
            inner = value.get("result")
            if isinstance(inner, dict):
                values_to_scan.append(inner.get("degradation_reasons"))
        elif isinstance(value, (list, tuple, set)):
            values_to_scan = list(value)
        else:
            values_to_scan = [value]
        for candidate in values_to_scan:
            if isinstance(candidate, (list, tuple, set)):
                iterable = candidate
            elif candidate:
                iterable = [candidate]
            else:
                continue
            for item in iterable:
                reason = str(item or "").strip()
                if (
                    DEGRADATION_REASON_RE.fullmatch(reason)
                    and reason not in reasons
                ):
                    reasons.append(reason)
    return reasons


# ##20261215 qing.zhou [PROJECT-ONLY] [OFFICIAL-DIFF]
def extract_pdf_recipe(
    pdf_path: str,
    max_pages: int | None = None,
    output_dir: str | None = None,
    project_id: str = "TODO_PROJECT",
    sample_id: str = "TODO_SAMPLE",
    include_eln_preview: bool = True,
) -> dict[str, Any]:
    """Extract a conservative recipe/process draft from PDF experimental text.

    Returns page-level evidence and: an ELN payload preview by default. This
    function never writes to the ELN database; a human must review the draft
    and explicitly call ``record_experiment`` afterward.
    """
    from agent.recipe_extractor import draft_to_eln_record, extract_recipe_from_pdf

    draft = extract_recipe_from_pdf(
        pdf_path,
        max_pages=max_pages,
        output_dir=output_dir,
    )
    if draft.get("status") == "error":
        return {
            "status": "error",
            "result": draft,
            "source": "local_engine:pymupdf+rules+pymatgen",
            "caveat": "PDF 未找到或无法读取",
            "review_required": True,
        }
    if draft.get("status") != "error" and include_eln_preview:
        draft["eln_record_preview"] = draft_to_eln_record(
            draft,
            project_id=project_id,
            sample_id=sample_id,
        )
    # The inner draft intentionally keeps its own ``source`` metadata dict.
    # Wrap it in the common tool envelope so ``source`` at the outer layer is
    # the engine string and status ``draft`` cannot be mistaken for tool error.
    return {
        "status": "degraded" if draft.get("warnings") else "ok",
        "result": draft,
        "source": "local_engine:pymupdf+rules+pymatgen",
        "caveat": "规则抽取结果是待审核草稿；本工具不会自动写入 ELN",
        "review_required": True,
    }


def extract_pdf_document(
    pdf_path: str,
    output_dir: str | None = None,
    min_image_width: int = 120,
    min_image_height: int = 80,
    max_images: int = 500,
) -> dict[str, Any]:
    """Extract page text and embedded raster images from a PDF."""

    source = Path(pdf_path)
    min_image_width = max(1, min(4096, int(min_image_width)))
    min_image_height = max(1, min(4096, int(min_image_height)))
    max_images = max(1, min(2000, int(max_images)))
    if not source.is_file():
        return {"status": "error", "error": "pdf_not_found", "path": str(source)}
    destination = (
        Path(output_dir) if output_dir else ROOT / "data" / "documents" / source.stem
    )
    image_dir = destination / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    source_bytes = source.read_bytes()
    document_id = _sha256(source_bytes)[:16]
    pages: list[dict[str, Any]] = []
    images: list[dict[str, Any]] = []
    seen_images: set[str] = set()
    with pymupdf.open(source) as document:
        for page_index, page in enumerate(document, 1):
            text = page.get_text("text").strip()
            pages.append({"page": page_index, "text": text})
            if len(images) >= max_images:
                continue
            for image_index, image_info in enumerate(page.get_images(full=True), 1):
                if len(images) >= max_images:
                    break
                xref = int(image_info[0])
                try:
                    raw = document.extract_image(xref)
                except Exception:
                    continue
                data = raw.get("image") or b""
                width = int(raw.get("width", 0))
                height = int(raw.get("height", 0))
                if (
                    not data
                    or width < int(min_image_width)
                    or height < int(min_image_height)
                ):
                    continue
                digest = _sha256(data)
                if digest in seen_images:
                    continue
                seen_images.add(digest)
                extension = str(raw.get("ext", "png")).lower()
                if extension == "jpeg":
                    extension = "jpg"
                if extension not in {"png", "jpg", "webp", "tiff", "bmp"}:
                    extension = "png"
                image_path = image_dir / f"page_{page_index:04d}_{image_index:02d}.{extension}"
                image_path.write_bytes(data)
                bbox = None
                try:
                    rect = page.get_image_bbox(image_info)
                    bbox = [float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1)]
                except Exception:
                    pass
                images.append(
                    {
                        "image_id": image_path.stem,
                        "path": str(image_path),
                        "page": page_index,
                        "bbox": bbox,
                        "width": width,
                        "height": height,
                        "sha256": digest,
                    }
                )

    text_path = destination / "document.md"
    text_path.write_text(
        "\n\n".join(
            f"<!-- page {page['page']} -->\n{page['text']}" for page in pages
        ),
        encoding="utf-8",
    )
    payload = {
        "status": "ok",
        "backend": "pymupdf_fallback",
        "document_id": document_id,
        "source": str(source),
        "source_sha256": _sha256(source_bytes),
        "pages": len(pages),
        "text_file": str(text_path),
        "images": images,
        "limitations": [
            "compound figures are not split into panels",
            "vector-only figures are not rasterized into curve candidates",
            "image classification requires chart.classify",
        ],
        "page_text": pages,
    }
    manifest_path = destination / "document.json"
    if not manifest_path.is_file() and (destination / "document_docling.json").is_file():
        manifest_path = destination / "document_docling.json"
    manifest_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    payload["manifest_file"] = str(manifest_path)
    return payload


def extract_pdf_document_mineru(
    pdf_path: str,
    output_dir: str | None = None,
    tier: str = "basic",
    pages: str = "all",
    wait_seconds: int = 300,
) -> dict[str, Any]:
    """Extract structured Markdown text through the isolated MinerU server."""

    source = Path(pdf_path)
    if not source.is_file():
        return {"status": "error", "error": "pdf_not_found", "path": str(source)}
    if not MINERU_BIN.is_file():
        return {"status": "error", "error": "mineru_not_installed"}
    tier = str(tier).strip().lower()
    if tier not in {"flash", "basic", "standard", "advanced"}:
        return {"status": "error", "error": "invalid_mineru_tier"}
    destination = (
        Path(output_dir) if output_dir else ROOT / "data" / "documents" / source.stem
    )
    destination.mkdir(parents=True, exist_ok=True)
    markdown_path = destination / "document_mineru.md"
    process = subprocess.run(
        [
            str(MINERU_BIN),
            "parse",
            str(source),
            "--tier",
            tier,
            "--pages",
            str(pages),
            "--wait",
            str(max(1, min(1800, int(wait_seconds)))),
            "--json",
            "--output",
            str(markdown_path),
        ],
        capture_output=True,
        text=True,
        timeout=1900,
    )
    if process.returncode != 0 or not markdown_path.is_file():
        return {
            "status": "error",
            "error": "mineru_parse_failed",
            "detail": (process.stderr or process.stdout or "")[-1500:],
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
        {
            "image_id": f"mineru_page_{index:04d}",
            "path": match.group(1),
            "page": None,
            "bbox": None,
        }
        for index, match in enumerate(
            re.finditer(r"!\[[^\]]*\]\(([^)]+)\)", markdown),
            1,
        )
    ]
    payload = {
        "status": "ok",
        "backend": f"mineru_{tier}",
        "source": str(source),
        "pages": len(page_text),
        "text_file": str(markdown_path),
        "images": images,
        "page_text": page_text,
        "limitations": [
            "Markdown mode does not expose picture bounding boxes",
            "figure crops should still be bound with PyMuPDF",
        ],
    }
    manifest_path = destination / "document_mineru.json"
    manifest_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    payload["manifest_file"] = str(manifest_path)
    return payload


def search_pdf_document(
    document_json: str,
    query: str,
    top_k: int = 5,
) -> dict[str, Any]:
    """BM25 search over page text extracted by extract_pdf_document."""

    path = Path(document_json)
    if not path.is_file():
        return {"status": "error", "error": "manifest_not_found"}
    payload = json.loads(path.read_text(encoding="utf-8"))
    chunks = [
        {
            "chunk_id": page["page"],
            "source": f"{payload.get('source', '')}#page={page['page']}",
            "page": page["page"],
            "text": page["text"],
            "tokens": {},
        }
        for page in payload.get("page_text", [])
        if page.get("text")
    ]
    if not chunks:
        return {"status": "ok", "results": [], "meta": {"index_size": 0}}
    from agent.retriever import build_index

    results = bm25_search(query, build_index(chunks), int(top_k))
    page_by_chunk = {chunk["chunk_id"]: chunk["page"] for chunk in chunks}
    for result in results:
        result["page"] = page_by_chunk.get(result.get("chunk_id"))
    result_payload = {
        "status": "ok",
        "results": results,
        "meta": {
            "document_id": payload.get("document_id"),
            "backend": payload.get("backend"),
        },
    }
    return result_payload


def extract_pdf_document_docling(
    pdf_path: str,
    output_dir: str | None = None,
    page_range: str | None = None,
) -> dict[str, Any]:
    """Extract PDF text, page provenance and pictures with Docling native mode."""

    source = Path(pdf_path)
    if not source.is_file():
        return {"status": "error", "error": "pdf_not_found", "path": str(source)}
    if not DOCLING_BIN.is_file():
        return {"status": "error", "error": "docling_not_installed"}
    destination = (
        Path(output_dir) if output_dir else ROOT / "data" / "documents" / source.stem
    )
    raw_dir = destination / "docling"
    raw_dir.mkdir(parents=True, exist_ok=True)
    command = [
        str(DOCLING_BIN),
        "convert",
        str(source),
        "--from",
        "pdf",
        "--pipeline",
        "native",
        "--to",
        "json",
        "--no-ocr",
        "--image-export-mode",
        "embedded",
        "--use-embedded-picture-images",
        "--output",
        str(raw_dir),
    ]
    if page_range:
        command.extend(["--page-range", str(page_range)])
    process = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=300,
    )
    if process.returncode != 0:
        return {
            "status": "error",
            "error": "docling_conversion_failed",
            "detail": (process.stderr or process.stdout or "")[-1500:],
        }
    json_files = sorted(raw_dir.glob("*.json"))
    if not json_files:
        return {"status": "error", "error": "docling_json_missing"}
    document = json.loads(json_files[-1].read_text(encoding="utf-8"))
    raw_pages = document.get("pages", {})
    if isinstance(raw_pages, dict):
        page_sizes = {
            int(page_number): page.get("size")
            for page_number, page in raw_pages.items()
            if str(page_number).isdigit() and isinstance(page, dict)
        }
    else:
        page_sizes = {
            int(page["page_no"]): page.get("size")
            for page in raw_pages
            if isinstance(page, dict) and page.get("page_no") is not None
        }
    page_lines: dict[int, list[str]] = {}
    for text in document.get("texts", []):
        value = str(text.get("text") or text.get("orig") or "").strip()
        if not value:
            continue
        for provenance in text.get("prov", []):
            page_number = int(provenance.get("page_no", 0))
            if page_number:
                page_lines.setdefault(page_number, []).append(value)
    pages = [
        {"page": page_number, "text": "\n".join(page_lines.get(page_number, []))}
        for page_number in sorted(page_lines)
    ]
    image_dir = destination / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    images = []
    for index, picture in enumerate(document.get("pictures", []), 1):
        provenance = (picture.get("prov") or [{}])[0]
        page_number = int(provenance.get("page_no", 0))
        bbox_data = provenance.get("bbox") or {}
        image_data = picture.get("image") or {}
        uri = str(image_data.get("uri") or "")
        if not uri.startswith("data:image/") or "," not in uri:
            continue
        mime, encoded = uri.split(",", 1)
        extension = "png" if "png" in mime else "jpg"
        image_path = image_dir / f"docling_page_{page_number:04d}_{index:02d}.{extension}"
        image_path.write_bytes(base64.b64decode(encoded))
        page_size = page_sizes.get(page_number) or {}
        page_height = float(page_size.get("height", 0) or 0)
        bbox = None
        if bbox_data and page_height:
            bbox = [
                float(bbox_data.get("l", 0)),
                page_height - float(bbox_data.get("t", 0)),
                float(bbox_data.get("r", 0)),
                page_height - float(bbox_data.get("b", 0)),
            ]
        size = image_data.get("size") or {}
        images.append(
            {
                "image_id": image_path.stem,
                "path": str(image_path),
                "page": page_number,
                "bbox": bbox,
                "width": int(size.get("width", 0) or 0),
                "height": int(size.get("height", 0) or 0),
            }
        )
    text_path = destination / "document_docling.md"
    text_path.write_text(
        "\n\n".join(
            f"<!-- page {page['page']} -->\n{page['text']}" for page in pages
        ),
        encoding="utf-8",
    )
    payload = {
        "status": "ok",
        "backend": "docling_native",
        "source": str(source),
        "pages": len(pages),
        "text_file": str(text_path),
        "images": images,
        "page_text": pages,
        "raw_docling_json": str(json_files[-1]),
        "limitations": [
            "native mode does not use the Docling layout model",
            "picture captions are present as text but are not attached by Docling",
        ],
    }
    manifest_path = destination / "document_docling.json"
    manifest_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    payload["manifest_file"] = str(manifest_path)
    return payload


def _caption_label(text: str) -> str | None:
    normalized = " ".join(text.split())
    # ##20261215 qing.zhou [PROJECT-ONLY]
    # 正文中的 "Figure 1a–b presents ..." 不是图注。只识别真正的图注起点，
    # 避免同一页出现 Figure 1 与假 Figure 1A 两个候选。
    if re.match(
        r"^\s*(?:Fig(?:ure)?\.?|FIGURE|图)\s*[A-Za-z]?\d+[A-Za-z]?"
        r"\s*[–—-]\s*[A-Za-z]?(?:\d+)?\b",
        normalized,
        re.IGNORECASE,
    ):
        return None
    if re.match(
        r"^\s*(?:Fig(?:ure)?\.?|FIGURE|图)\s*[A-Za-z]?\d+[A-Za-z]?"
        r"\s+(?:presents|shows|illustrates|depicts|displays|reports|"
        r"summarizes|gives|demonstrates)\b",
        normalized,
        re.IGNORECASE,
    ):
        return None
    match = CAPTION_RE.match(normalized)
    return match.group(1).upper() if match else None


def _caption_panel_count(caption: str) -> int | None:
    """Count explicit panel labels in a caption, including ranges like (e–h)."""

    text = str(caption or "")
    letters: set[str] = set()
    for start, end in re.findall(
        r"\(?([a-h])\s*[–—-]\s*([a-h])\)?",
        text,
        re.IGNORECASE,
    ):
        start_i, end_i = ord(start.lower()), ord(end.lower())
        if start_i <= end_i:
            letters.update(chr(value) for value in range(start_i, end_i + 1))
    for letter in re.findall(
        r"(?:\(|(?<![\w]))([a-h])\)",
        text,
        re.IGNORECASE,
    ):
        letters.add(letter.lower())
    return len(letters) if len(letters) >= 2 else None


def _segments(active: np.ndarray, min_length: int, min_gap: int) -> list[tuple[int, int]]:
    indices = np.flatnonzero(active)
    if len(indices) == 0:
        return []
    runs: list[tuple[int, int]] = []
    start = previous = int(indices[0])
    for value in indices[1:]:
        value = int(value)
        if value > previous + 1:
            runs.append((start, previous + 1))
            start = value
        previous = value
    runs.append((start, previous + 1))
    merged: list[tuple[int, int]] = []
    for run in runs:
        if merged and run[0] - merged[-1][1] < min_gap:
            merged[-1] = (merged[-1][0], run[1])
        else:
            merged.append(run)
    return [run for run in merged if run[1] - run[0] >= min_length]


def _box_area(box: tuple[int, int, int, int]) -> int:
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def _trim_box_to_ink(
    ink: np.ndarray,
    box: tuple[int, int, int, int],
    pad: int = 4,
) -> tuple[int, int, int, int] | None:
    height, width = ink.shape[:2]
    x0, y0, x1, y1 = box
    x0 = max(0, min(width, int(x0)))
    x1 = max(0, min(width, int(x1)))
    y0 = max(0, min(height, int(y0)))
    y1 = max(0, min(height, int(y1)))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    local = ink[y0:y1, x0:x1]
    ys, xs = np.where(local)
    if len(xs) < 40:
        return None
    return (
        max(0, x0 + int(xs.min()) - pad),
        max(0, y0 + int(ys.min()) - pad),
        min(width, x0 + int(xs.max()) + pad + 1),
        min(height, y0 + int(ys.max()) + pad + 1),
    )


def _cut_positions(
    ink: np.ndarray,
    box: tuple[int, int, int, int],
    *,
    axis: str,
    parts: int,
) -> list[int]:
    """Find low-ink cut lines near equally spaced positions inside one box."""

    x0, y0, x1, y1 = box
    region = ink[y0:y1, x0:x1]
    if parts <= 1 or region.size == 0:
        return []
    projection = region.sum(axis=1 if axis == "y" else 0).astype(float)
    if len(projection) >= 3:
        projection = np.convolve(
            projection,
            np.ones(3, dtype=float),
            mode="same",
        )
    span = len(projection)
    offset = y0 if axis == "y" else x0
    cuts: list[int] = []
    for index in range(1, parts):
        ideal = int(round(span * index / parts))
        window = max(6, int(span * 0.11))
        low = max(1, ideal - window)
        high = min(span - 1, ideal + window + 1)
        if high <= low:
            cuts.append(offset + min(max(1, ideal), span - 1))
            continue
        values = projection[low:high]
        minimum = float(values.min())
        candidates = [
            low + idx for idx, value in enumerate(values)
            if float(value) <= minimum + 1e-9
        ]
        chosen = min(candidates, key=lambda value: abs(value - ideal))
        cuts.append(offset + chosen)
    # ##20261220 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # Overlapping search windows can pick the same low-ink pixel for two
    # neighbouring cuts.  ``dict.fromkeys`` then silently shortens the cut
    # list, while ``_split_box_grid`` assumes exactly ``parts - 1`` interior
    # cuts.  On captioned compound figures this caused an IndexError and made
    # the whole PDF fail during figure localization.  Keep the low-ink choice,
    # then fill any collisions with the nearest unused evenly-spaced position.
    unique = sorted(dict.fromkeys(cuts))
    if len(unique) < parts - 1:
        for index in range(1, parts):
            fallback = offset + max(
                1,
                min(span - 1, int(round(span * index / parts))),
            )
            candidate = fallback
            distance = 1
            while candidate in unique and distance < span:
                left = fallback - distance
                right = fallback + distance
                if left > offset and left not in unique:
                    candidate = left
                    break
                if right < offset + span - 1 and right not in unique:
                    candidate = right
                    break
                distance += 1
            if candidate not in unique:
                unique.append(candidate)
            if len(unique) >= parts - 1:
                break
    # A box narrower than the requested panel count cannot provide distinct
    # integer cuts.  Returning empty lets ``_split_box_grid`` fall back to the
    # intact box instead of indexing past the end of the list.
    if len(unique) < parts - 1:
        return []
    return sorted(unique)[: parts - 1]


def _grid_shape(parts: int, width: int, height: int) -> tuple[int, int]:
    """Choose rows x cols with the most panel-like cell aspect ratio."""

    candidates = [
        (rows, parts // rows)
        for rows in range(1, parts + 1)
        if parts % rows == 0
    ]
    if not candidates:
        return 1, parts

    def score(shape: tuple[int, int]) -> float:
        rows, cols = shape
        aspect = (width / max(1, cols)) / max(1e-6, height / max(1, rows))
        return abs(math.log(max(1e-6, aspect)))

    return min(candidates, key=score)


def _split_box_grid(
    ink: np.ndarray,
    box: tuple[int, int, int, int],
    parts: int,
) -> list[tuple[int, int, int, int]]:
    x0, y0, x1, y1 = box
    if parts <= 1 or x1 - x0 < 40 or y1 - y0 < 40:
        return [box]
    rows, cols = _grid_shape(parts, x1 - x0, y1 - y0)
    y_cuts = [y0] + _cut_positions(
        ink, box, axis="y", parts=rows
    ) + [y1]
    x_cuts = [x0] + _cut_positions(
        ink, box, axis="x", parts=cols
    ) + [x1]
    # ##20261220 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # Never assume the cut helpers produced enough unique positions.  A tiny
    # or heavily merged subfigure must remain one valid crop, not crash the
    # entire paper workflow with an IndexError.
    if len(y_cuts) != rows + 1 or len(x_cuts) != cols + 1:
        return [box]
    cells: list[tuple[int, int, int, int]] = []
    for row in range(rows):
        for col in range(cols):
            cell = (
                x_cuts[col],
                y_cuts[row],
                x_cuts[col + 1],
                y_cuts[row + 1],
            )
            trimmed = _trim_box_to_ink(ink, cell, pad=5)
            if trimmed is not None:
                cells.append(trimmed)
    return cells or [box]


def _expand_boxes_to_expected(
    ink: np.ndarray,
    boxes: list[tuple[int, int, int, int]],
    expected_panels: int | None,
) -> list[tuple[int, int, int, int]]:
    """Recover merged subfigures when the caption declares more panels."""

    result = list(boxes)
    if not expected_panels or expected_panels <= len(result):
        return result
    guard = 0
    while len(result) < expected_panels and guard < 4:
        guard += 1
        index = max(range(len(result)), key=lambda i: _box_area(result[i]))
        box = result[index]
        parts = expected_panels - len(result) + 1
        cells = _split_box_grid(ink, box, parts)
        if len(cells) <= 1:
            break
        result = result[:index] + cells + result[index + 1:]
    return result


def _whitespace_panel_boxes(
    image_path: str,
    expected_panels: int | None = None,
) -> list[tuple[int, int, int, int]]:
    """Split common compound figures on broad white gutters."""

    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        return []
    height, width = image.shape[:2]
    ink = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) < 248
    row_active = ink.sum(axis=1) > max(2, int(width * 0.004))
    row_bands = _segments(
        row_active,
        min_length=max(70, int(height * 0.09)),
        min_gap=max(3, int(height * 0.003)),
    )
    if not row_bands:
        row_bands = [(0, height)]

    boxes: list[tuple[int, int, int, int]] = []
    for y0, y1 in row_bands:
        band_ink = ink[y0:y1]
        col_active = band_ink.sum(axis=0) > max(2, int((y1 - y0) * 0.006))
        col_bands = _segments(
            col_active,
            min_length=max(50, int(width * 0.06)),
            min_gap=max(4, int(width * 0.008)),
        )
        if not col_bands:
            col_bands = [(0, width)]
        boxes.extend((x0, y0, x1, y1) for x0, x1 in col_bands)

    # Reject tiny decorations, then trim blank margins from every panel.
    panels: list[tuple[int, int, int, int]] = []
    for x0, y0, x1, y1 in boxes:
        if x1 - x0 < max(60, width * 0.08) or y1 - y0 < max(50, height * 0.08):
            continue
        local = ink[y0:y1, x0:x1]
        ys, xs = np.where(local)
        if len(xs) < 100:
            continue
        pad = 4
        panels.append(
            (
                max(0, x0 + int(xs.min()) - pad),
                max(0, y0 + int(ys.min()) - pad),
                min(width, x0 + int(xs.max()) + pad + 1),
                min(height, y0 + int(ys.max()) + pad + 1),
            )
        )
    if not panels:
        panels = [(0, 0, width, height)]
    return _expand_boxes_to_expected(ink, panels, expected_panels)


def _axis_yolo_panel_boxes(
    image_path: str,
) -> tuple[list[tuple[int, int, int, int]], str]:
    """Use Axis YOLO boxes, with an explicit CPU fallback on CUDA failure."""

    if not AXIS_CHECKPOINT.is_file():
        return [], "axis_yolo_unavailable"
    try:
        from matcurvs_patch.plottracer_adapter import predict_axis_boxes

        prediction = predict_axis_boxes(
            image_path,
            checkpoint=str(AXIS_CHECKPOINT),
            confidence=0.5,
        )
    except Exception:
        return [], "axis_yolo_failed"
    boxes = prediction.get("boxes") or []
    if not boxes:
        return [], "axis_yolo_empty"
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        return [], "image_unreadable"
    height, width = image.shape[:2]
    crops: list[tuple[int, int, int, int]] = []
    for box in sorted(boxes, key=lambda item: (item["y1"], item["x1"])):
        box_width = max(1.0, float(box["x2"] - box["x1"]))
        box_height = max(1.0, float(box["y2"] - box["y1"]))
        x0 = max(0, int(round(box["x1"] - 0.20 * box_width)))
        y0 = max(0, int(round(box["y1"] - 0.08 * box_height)))
        x1 = min(width, int(round(box["x2"] + 0.06 * box_width)))
        y1 = min(height, int(round(box["y2"] + 0.24 * box_height)))
        crops.append((x0, y0, x1, y1))
    crops.sort(key=lambda crop: (crop[1], crop[0]))
    return crops, str(prediction.get("axis_source") or "axis_yolo")


def _axis_instance_panel_boxes(
    image_path: str,
    expected_panels: int | None = None,
) -> tuple[list[tuple[int, int, int, int]], dict[str, Any]]:
    """Split compound figures from independent axis instances.

    ##20261221 qing.zhou [PROJECT-ONLY] [GENERALIZABLE]
    Whitespace projection can only separate visible gutters and Axis YOLO is a
    whole-figure detector.  Neither can reliably split two independently framed
    charts inside one photo/vector crop, or separate a chart embedded below a
    schematic.  This deterministic pass builds candidate plot rectangles from
    axis rules, ranks plot-like frames, removes outer containers, and expands the
    surviving frames into panel crops.  It never reads the file name or hash.
    """
    try:
        boxes, diagnostics = select_plot_panel_boxes_from_path(
            image_path,
            expected_panels=expected_panels,
        )
    except Exception as exc:
        return [], {
            "method": "axis_instance_graph_v1",
            "candidate_frame_count": 0,
            "selected_frame_count": 0,
            "reason": f"axis_graph_failed:{type(exc).__name__}",
        }
    return boxes, diagnostics


def _write_panel_crops(
    image_path: str,
    boxes: list[tuple[int, int, int, int]],
    output_dir: Path,
) -> list[Path]:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None or not boxes:
        return []
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for index, (x0, y0, x1, y1) in enumerate(boxes, 1):
        path = output_dir / f"panel_{index:02d}.png"
        cv2.imwrite(str(path), image[y0:y1, x0:x1])
        paths.append(path)
    return paths


def _image_dimensions(image_path: str | Path) -> list[int] | None:
    """Return ``[width, height]`` for a readable image without changing it."""

    image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if image is None:
        return None
    height, width = image.shape[:2]
    if width <= 0 or height <= 0:
        return None
    return [int(width), int(height)]


def _panel_bbox_records(
    boxes: list[tuple[int, int, int, int]] | None,
    *,
    image_size: list[int] | None,
    figure_bbox: list[float] | None,
    panel_routing: str | None,
) -> list[dict[str, Any]]:
    """Map pixel panel boxes to normalized and PDF-point coordinates.

    The numeric confidence is a routing heuristic, not a calibrated accuracy
    probability.  It records which deterministic/local geometry source
    produced the panel split so downstream consumers can decide whether manual
    review is required.
    """

    width = int((image_size or [0, 0])[0] or 0)
    height = int((image_size or [0, 0])[1] or 0)
    source = str(panel_routing or "unknown")
    if source.startswith("axis_instance"):
        confidence = 0.85
        bbox_source = "axis_instance_graph"
    elif source.startswith("axis_yolo"):
        confidence = 0.80
        bbox_source = "axis_yolo"
    elif source == "whitespace":
        confidence = 0.55
        bbox_source = "whitespace_projection"
    elif "failed" in source or "fallback" in source or "keep_figure" in source:
        confidence = 0.25
        bbox_source = "figure_fallback"
    else:
        confidence = 0.50
        bbox_source = source
    if source.endswith("_count_mismatch"):
        confidence = min(confidence, 0.45)

    figure_rect = None
    if isinstance(figure_bbox, (list, tuple)) and len(figure_bbox) >= 4:
        try:
            figure_rect = [float(value) for value in figure_bbox[:4]]
        except (TypeError, ValueError):
            figure_rect = None

    records: list[dict[str, Any]] = []
    for box in boxes or []:
        if not isinstance(box, (list, tuple)) or len(box) < 4:
            records.append({
                "bbox_pixel": None,
                "bbox_normalized": None,
                "bbox_pdf": None,
                "bbox_source": bbox_source,
                "bbox_confidence": confidence,
                "bbox_confidence_kind": "routing_heuristic",
            })
            continue
        try:
            x0, y0, x1, y1 = [int(round(float(value))) for value in box[:4]]
        except (TypeError, ValueError):
            x0 = y0 = x1 = y1 = 0
        x0, x1 = sorted((max(0, x0), min(width, x1))) if width else sorted((x0, x1))
        y0, y1 = sorted((max(0, y0), min(height, y1))) if height else sorted((y0, y1))
        normalized = None
        if width > 0 and height > 0:
            normalized = [
                round(x0 / width, 6),
                round(y0 / height, 6),
                round(x1 / width, 6),
                round(y1 / height, 6),
            ]
        pdf_bbox = None
        if normalized and figure_rect:
            fx0, fy0, fx1, fy1 = figure_rect
            width_points = fx1 - fx0
            height_points = fy1 - fy0
            pdf_bbox = [
                round(fx0 + normalized[0] * width_points, 4),
                round(fy0 + normalized[1] * height_points, 4),
                round(fx0 + normalized[2] * width_points, 4),
                round(fy0 + normalized[3] * height_points, 4),
            ]
        records.append({
            "bbox_pixel": [x0, y0, x1, y1] if width and height else list(box[:4]),
            "bbox_normalized": normalized,
            "bbox_pdf": pdf_bbox,
            "bbox_source": bbox_source,
            "bbox_confidence": confidence,
            "bbox_confidence_kind": "routing_heuristic",
        })
    return records


def _caption_binding_confidence(gap_points: float | None) -> float:
    """Heuristic link strength for a same-page caption/figure association."""

    if gap_points is None:
        return 0.55
    gap = max(0.0, float(gap_points))
    if gap <= 40:
        return 0.95
    if gap <= 120:
        return 0.85
    if gap <= 320:
        return 0.65
    return 0.45


def _split_compound_figure(
    image_path: str,
    output_dir: Path,
    expected_panels: int | None = None,
) -> list[Path]:
    boxes, _diagnostics = _axis_instance_panel_boxes(
        image_path,
        expected_panels=expected_panels,
    )
    if len(boxes) < 2:
        boxes = _whitespace_panel_boxes(image_path, expected_panels)
    return _write_panel_crops(image_path, boxes, output_dir)


def _axis_yolo_panels(
    image_path: str,
    output_dir: Path,
) -> list[Path]:
    boxes, _ = _axis_yolo_panel_boxes(image_path)
    return _write_panel_crops(image_path, boxes, output_dir)


def _segment_figure_panels(
    image_path: str,
    output_dir: Path,
    expected_panels: int | None = None,
    diagnostics_out: dict[str, Any] | None = None,
) -> tuple[list[Path], str]:
    """Combine axis-instance, Axis YOLO and whitespace panel candidates."""

    yolo_boxes, yolo_source = _axis_yolo_panel_boxes(image_path)
    whitespace_boxes = _whitespace_panel_boxes(
        image_path,
        expected_panels=expected_panels,
    )
    axis_boxes, axis_diagnostics = _axis_instance_panel_boxes(
        image_path,
        expected_panels=expected_panels,
    )

    # Independent axis instances are stronger evidence than a gutter count:
    # one caption letter can contain multiple quantitative plots, while a
    # schematic has no useful numeric axis.  Use the axis graph whenever it
    # found at least two plot-like frames, or agrees with a single-panel figure.
    axis_graph_usable = bool(
        len(axis_boxes) >= 2
        or (expected_panels == 1 and len(axis_boxes) == 1)
    )
    if axis_graph_usable:
        selected_boxes = axis_boxes
        selected_source = (
            "axis_instance_graph"
            f":{int(axis_diagnostics.get('selected_frame_count') or len(axis_boxes))}"
        )
        if diagnostics_out is not None:
            diagnostics_out.update({
                "selected_source": selected_source,
                "axis_instance": axis_diagnostics,
                "axis_yolo_box_count": len(yolo_boxes),
                "whitespace_box_count": len(whitespace_boxes),
                "selected_boxes_pixel": [list(box) for box in selected_boxes],
            })
        paths = _write_panel_crops(image_path, selected_boxes, output_dir)
        return paths, selected_source

    candidates: list[tuple[list[tuple[int, int, int, int]], str]] = [
        (whitespace_boxes, "whitespace"),
    ]
    if yolo_boxes:
        candidates.append((yolo_boxes, yolo_source))

    def candidate_score(
        item: tuple[list[tuple[int, int, int, int]], str],
    ) -> tuple[float, float, float]:
        boxes, source = item
        count_error = (
            abs(len(boxes) - expected_panels)
            if expected_panels else 0.0
        )
        exact = 1.0 if expected_panels and len(boxes) == expected_panels else 0.0
        source_bonus = (
            0.4 if source.startswith("axis_yolo") else 0.3 if source == "whitespace" else 0.0
        )
        # Without an expected count, prefer semantic YOLO only when its box
        # count is not lower than the whitespace candidate.
        if not expected_panels and yolo_boxes and len(yolo_boxes) < len(whitespace_boxes):
            source_bonus = 0.0
        return (exact, -count_error, source_bonus)

    selected_boxes, selected_source = max(candidates, key=candidate_score)
    if expected_panels and len(selected_boxes) != expected_panels:
        selected_source = f"{selected_source}_count_mismatch"
    if diagnostics_out is not None:
        diagnostics_out.update({
            "selected_source": selected_source,
            "axis_instance": axis_diagnostics,
            "axis_yolo_box_count": len(yolo_boxes),
            "whitespace_box_count": len(whitespace_boxes),
            "selected_boxes_pixel": [list(box) for box in selected_boxes],
        })
    paths = _write_panel_crops(image_path, selected_boxes, output_dir)
    return paths, selected_source


def _classify_panel(image_path: str) -> dict[str, Any]:
    """Cheap chart routing before a vision model or MatCurvs is called."""

    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        return {"chart_type": "other", "confidence": 0.0, "error": "image_unreadable"}
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    ink = gray < 245
    dark_ink = gray < 180
    foreground_ratio = float(ink.mean())
    dark_ink_ratio = float(dark_ink.mean())
    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        threshold=max(30, min(height, width) // 5),
        minLineLength=int(min(height, width) * 0.28),
        maxLineGap=max(5, int(min(height, width) * 0.03)),
    )
    horizontal = vertical = 0
    longest_horizontal_ratio = 0.0
    longest_vertical_ratio = 0.0
    if lines is not None:
        for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
            if abs(y2 - y1) <= max(2, abs(x2 - x1) * 0.03):
                horizontal += 1
                longest_horizontal_ratio = max(
                    longest_horizontal_ratio,
                    abs(float(x2 - x1)) / max(1.0, float(width)),
                )
            elif abs(x2 - x1) <= max(2, abs(y2 - y1) * 0.03):
                vertical += 1
                longest_vertical_ratio = max(
                    longest_vertical_ratio,
                    abs(float(y2 - y1)) / max(1.0, float(height)),
                )
    # ##20261215 qing.zhou [PROJECT-ONLY] [HARD-PATH]
    # 过去用 non-white ratio < 0.35 判断曲线图，带浅黄/浅绿背景的谱图会被
    # 误判成 other。现在要求“横纵方向都有接近通栏的轴线”，再用深色墨迹比例
    # 区分图与照片；因此彩色背景谱图能进入曲线提取，结构示意图仍被拒绝。
    has_frame = horizontal >= 1 and vertical >= 1
    has_chart_frame = (
        longest_horizontal_ratio >= 0.55
        and longest_vertical_ratio >= 0.55
    )
    chart_type = (
        "line_chart"
        if has_chart_frame and dark_ink_ratio < 0.48
        else "other"
    )
    if chart_type == "line_chart":
        confidence = min(
            0.95,
            0.55 + 0.10 * min(horizontal, 2) + 0.10 * min(vertical, 2),
        )
    elif has_frame:
        confidence = 0.45
    else:
        confidence = 0.25
    return {
        "chart_type": chart_type,
        "confidence": round(float(confidence), 3),
        "foreground_ratio": round(foreground_ratio, 4),
        "dark_ink_ratio": round(dark_ink_ratio, 4),
        "horizontal_rules": horizontal,
        "vertical_rules": vertical,
        "longest_horizontal_ratio": round(longest_horizontal_ratio, 3),
        "longest_vertical_ratio": round(longest_vertical_ratio, 3),
        "classifier": "opencv_axis_heuristic",
    }


def _is_line_like_chart(chart_type: str) -> bool:
    normalized = re.sub(r"[_-]+", " ", str(chart_type).strip().lower())
    return normalized in {"line chart", "scatter plot"}


def _non_chart_caption_reason(caption: str) -> str | None:
    """Reject figure captions that clearly describe structural illustrations."""
    normalized = re.sub(
        r"\s+",
        " ",
        str(caption or "").lower(),
    )
    chart_phrases = (
        "as a function of",
        "voltage profile",
        "energy profile",
        "curve",
        "diffusivit",
        "current density",
        "capacity versus",
        "capacity as a function",
    )
    has_chart_phrase = any(phrase in normalized for phrase in chart_phrases)
    phrases = {
        "top and side views": "structure_views",
        "top and side view": "structure_views",
        "side views of final structure": "structure_views",
        "final structure": "structure_model",
        "structural relaxation": "structure_model",
        "crystal structure": "structure_model",
        "atomic structure": "structure_model",
        "molecular structure": "structure_model",
        "antisite structure": "structure_model",
        "antisite structures": "structure_model",
        "transport trajectory": "migration_diagram",
        "migration pathway": "migration_diagram",
        "diffusion pathway": "migration_diagram",
        "li+ transport": "migration_diagram",
        "schematic illustration": "schematic",
        "schematic diagram": "schematic",
        "schematic drawing": "schematic",
        "schematic of": "schematic",
        "illustration of": "schematic",
        "flow chart": "process_diagram",
        "workflow diagram": "process_diagram",
        "structure-properties relationships": "concept_diagram",
        "structure–properties relationships": "concept_diagram",
        "structure– properties relationships": "concept_diagram",
        "device architecture": "device_diagram",
        "fabrication process": "process_diagram",
        "synthesis process": "process_diagram",
        "synthesis route": "process_diagram",
    }
    for phrase, reason in phrases.items():
        if phrase in normalized:
            if has_chart_phrase:
                return None
            return reason
    return None


def _quantitative_panel_gate(result: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    """Reject schematic illustrations that contain no quantitative axis evidence.

    PDF compound figures often contain energy landscapes, neural-network block
    diagrams, atomic structures, and other illustrations next to real plots.
    OpenCV line detection alone sees their arrows and frames as axes.  The
    MatCurvs semantic pass provides an independent structural signal
    (``axis_tick_hints``): a genuine plot has numeric ticks on at least one
    side, or an axis calibration/auto-axis probe succeeded.  When every one of
    those is absent, writing curves/CSV/XLSX would turn a diagram into fake
    training data, so the panel is recorded as ``not_chart`` instead.
    """
    data = result.get("result") if isinstance(result.get("result"), dict) else result
    data = data if isinstance(data, dict) else {}
    curves = list(data.get("curves") or [])
    if not curves:
        return False, {"applied": False, "reason": "no_curves"}
    semantics = data.get("semantic_context")
    if not isinstance(semantics, dict) or not semantics.get("available", False):
        return False, {"applied": False, "reason": "semantic_context_unavailable"}
    hints = semantics.get("axis_tick_hints")
    if not isinstance(hints, dict):
        return False, {"applied": False, "reason": "axis_tick_hints_unavailable"}
    try:
        left_ticks = int(hints.get("left_numeric_ticks") or 0)
        bottom_ticks = int(hints.get("bottom_numeric_ticks") or 0)
    except (TypeError, ValueError):
        left_ticks = bottom_ticks = 0
    auto_plausible = bool(hints.get("automatic_axis_plausible"))
    calibration = data.get("calibration") if isinstance(data.get("calibration"), dict) else {}
    calibrated_axis = bool(
        calibration.get("x_axis_calibrated")
        or calibration.get("y_axis_calibrated")
        or calibration.get("calibrated")
    )
    probe = data.get("automatic_axis_probe")
    probe_ok = bool(
        isinstance(probe, dict)
        and (probe.get("plausible") or probe.get("selected"))
    )
    skip = bool(
        left_ticks == 0
        and bottom_ticks == 0
        and not auto_plausible
        and not calibrated_axis
        and not probe_ok
    )
    evidence = {
        "applied": skip,
        "reason": (
            "no_numeric_axis_ticks_or_calibration"
            if skip else "quantitative_axis_evidence_present"
        ),
        "left_numeric_ticks": left_ticks,
        "bottom_numeric_ticks": bottom_ticks,
        "automatic_axis_plausible": auto_plausible,
        "axis_calibrated": calibrated_axis,
        "raw_curve_count": len(curves),
    }
    return skip, evidence


def _save_curve_overlay(
    panel_image_path: str,
    panel_result_file: str,
    output_path: Path,
) -> str | None:
    """Draw extracted pixel trajectories on the saved panel image."""
    image = cv2.imread(panel_image_path, cv2.IMREAD_COLOR)
    if image is None:
        return None
    payload = json.loads(
        Path(panel_result_file).read_text(encoding="utf-8")
    )
    result = (
        payload.get("extraction", {}).get("result")
        or payload.get("result")
        or payload
    )
    curves = result.get("curves") or []
    height, width = image.shape[:2]
    calibration = result.get("calibration") if isinstance(result.get("calibration"), dict) else {}
    frame_candidates = [
        result.get("plot_area"),
        calibration.get("plot_area"),
        ((calibration.get("axis_detection") or {}).get("plot_area")),
    ]
    plot_frame = (0.0, 0.0, float(width - 1), float(height - 1))
    for candidate in frame_candidates:
        if not isinstance(candidate, (list, tuple)) or len(candidate) < 4:
            continue
        try:
            values = [float(value) for value in candidate[:4]]
        except (TypeError, ValueError):
            continue
        if not all(np.isfinite(value) for value in values):
            continue
        x0, y0, x1, y1 = values
        if max(abs(x0), abs(y0), abs(x1), abs(y1)) <= 1.5:
            x0, x1 = x0 * width, x1 * width
            y0, y1 = y0 * height, y1 * height
        if x1 > x0 and y1 > y0:
            plot_frame = (x0, y0, x1, y1)
            break
    palette = overlay_colors_for_classes([
        str(curve.get("color_class") or "")
        for curve in curves
    ])
    for index, curve in enumerate(curves):
        points, _point_source = curve_overlay_pixel_points(
            curve,
            (height, width),
            plot_frame=plot_frame,
            calibration=calibration,
        )
        color = palette[index % len(palette)]
        for point in points:
            x = int(round(float(point[0])))
            y = int(round(float(point[1])))
            if x < 0 or y < 0 or x >= width or y >= height:
                continue
            cv2.circle(image, (x, y), 1, color, -1)
        if points:
            x0 = int(round(float(points[0][0])))
            y0 = int(round(float(points[0][1])))
            cv2.putText(
                image,
                str(curve.get("label") or index + 1),
                (max(0, min(width - 80, x0 + 2)), max(12, min(height - 2, y0 - 2))),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA,
            )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), image):
        return None
    return str(output_path)


def find_pdf_figures(
    pdf_path: str,
    output_dir: str | None = None,
    page: int | None = None,
    query: str | None = None,
    render_dpi: int = 240,
) -> dict[str, Any]:
    """Find captioned figures, bind them to images/vector art, and split panels."""

    source = Path(pdf_path)
    if not source.is_file():
        return {"status": "error", "error": "pdf_not_found", "path": str(source)}
    destination = (
        Path(output_dir) if output_dir else ROOT / "data" / "documents" / source.stem
    )
    manifest_path = destination / "document.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = extract_pdf_document(str(source), output_dir=str(destination))
    images_by_page: dict[int, list[dict[str, Any]]] = {}
    for image in manifest.get("images", []):
        images_by_page.setdefault(int(image.get("page", 0)), []).append(image)

    figures: list[dict[str, Any]] = []
    query_terms = [
        token.lower()
        for token in re.findall(r"[A-Za-z0-9\u4e00-\u9fff]{3,}", query or "")
    ]
    scale = max(1.0, float(render_dpi) / 72.0)
    with pymupdf.open(source) as document:
        pages = [document[page - 1]] if page is not None else list(document)
        for page_index, pdf_page in enumerate(pages, 1):
            actual_page = int(page) if page is not None else page_index
            captions: list[tuple[str, str, pymupdf.Rect]] = []
            for block in pdf_page.get_text("blocks", sort=True):
                text = " ".join(str(block[4]).split())
                label = _caption_label(text)
                if label and len(text) >= 12:
                    captions.append((label, text, pymupdf.Rect(block[:4])))
            # Same page + same label can appear once as a real caption and once
            # as a body-text reference. Keep the most caption-like block only.
            deduplicated: dict[str, tuple[str, str, pymupdf.Rect]] = {}
            for candidate in captions:
                label, text, _ = candidate
                existing = deduplicated.get(label)
                if existing is None or len(text) > len(existing[1]):
                    deduplicated[label] = candidate
            captions = list(deduplicated.values())
            for label, caption, caption_rect in captions:
                if query_terms and not any(term in caption.lower() for term in query_terms):
                    continue
                bound_image: dict[str, Any] | None = None
                best_gap = float("inf")
                for image in images_by_page.get(actual_page, []):
                    bbox = image.get("bbox")
                    if not bbox:
                        continue
                    rect = pymupdf.Rect(bbox)
                    if rect.y1 <= caption_rect.y0 + 4:
                        gap = max(0.0, caption_rect.y0 - rect.y1)
                    elif rect.y0 >= caption_rect.y1 - 4:
                        gap = max(0.0, rect.y0 - caption_rect.y1) + 30.0
                    else:
                        continue
                    if gap < best_gap and gap <= 320:
                        best_gap, bound_image = gap, image
                caption_gap = best_gap if math.isfinite(best_gap) else None

                figure_path: Path | None = None
                source_kind = "raster"
                embedded_image_path: str | None = None
                image_bbox_pdf: list[float] | None = None
                bbox: list[float] | None = bound_image.get("bbox") if bound_image else None
                if bound_image and Path(bound_image["path"]).is_file():
                    embedded_image_path = bound_image["path"]
                    image_rect = pymupdf.Rect(bound_image["bbox"])
                    image_bbox_pdf = [
                        float(bound_image["bbox"][0]),
                        float(bound_image["bbox"][1]),
                        float(bound_image["bbox"][2]),
                        float(bound_image["bbox"][3]),
                    ]
                    # Scientific plots often keep tick labels and axis titles as
                    # PDF text outside the embedded raster. Render the page
                    # region around the image so OCR receives the complete axes.
                    if image_rect.y1 <= caption_rect.y0:
                        bottom_limit = max(image_rect.y1, caption_rect.y0 - 1)
                    else:
                        bottom_limit = min(pdf_page.rect.y1, image_rect.y1 + 24)
                    clip = pymupdf.Rect(
                        max(0, image_rect.x0 - 22),
                        max(0, image_rect.y0 - 14),
                        min(pdf_page.rect.x1, image_rect.x1 + 42),
                        min(bottom_limit, image_rect.y1 + 30),
                    )
                    figure_path = (
                        destination
                        / "figures"
                        / f"page_{actual_page:04d}_figure_{label}_render.png"
                    )
                    figure_path.parent.mkdir(parents=True, exist_ok=True)
                    pixmap = pdf_page.get_pixmap(
                        matrix=pymupdf.Matrix(scale, scale),
                        clip=clip,
                        alpha=False,
                    )
                    pixmap.save(str(figure_path))
                    source_kind = "raster_page_render"
                    bbox = [float(clip.x0), float(clip.y0), float(clip.x1), float(clip.y1)]
                else:
                    drawings = []
                    for drawing in pdf_page.get_drawings():
                        rect = pymupdf.Rect(drawing["rect"])
                        if rect.get_area() < 25 or rect.width < 15 or rect.height < 8:
                            continue
                        if caption_rect.y0 - 340 <= rect.y0 and rect.y1 <= caption_rect.y1 + 10:
                            drawings.append(rect)
                    if drawings:
                        clip = pymupdf.Rect(drawings[0])
                        for rect in drawings[1:]:
                            clip |= rect
                        clip = pymupdf.Rect(
                            max(0, clip.x0 - 8),
                            max(0, clip.y0 - 8),
                            min(pdf_page.rect.x1, clip.x1 + 8),
                            min(pdf_page.rect.y1, clip.y1 + 8),
                        )
                        if clip.width >= 60 and clip.height >= 45:
                            figure_path = (
                                destination
                                / "figures"
                                / f"page_{actual_page:04d}_figure_{label}.png"
                            )
                            figure_path.parent.mkdir(parents=True, exist_ok=True)
                            pixmap = pdf_page.get_pixmap(
                                matrix=pymupdf.Matrix(scale, scale),
                                clip=clip,
                                alpha=False,
                            )
                            pixmap.save(str(figure_path))
                            source_kind = "vector_render"
                            bbox = [float(clip.x0), float(clip.y0), float(clip.x1), float(clip.y1)]
                            if clip.y1 <= caption_rect.y0 + 4:
                                caption_gap = max(0.0, float(caption_rect.y0 - clip.y1))
                            else:
                                caption_gap = max(0.0, float(clip.y0 - caption_rect.y1)) + 30.0
                if figure_path is None:
                    continue

                figure_id = f"p{actual_page}_f{label}"
                render_bbox_pdf = list(bbox) if bbox else None
                figure_image_size = _image_dimensions(figure_path)

                caption_rejection = _non_chart_caption_reason(caption)
                family_info = infer_chart_family_from_text(caption)
                expected_panels = _caption_panel_count(caption)
                panel_dir = destination / "panels" / f"page_{actual_page:04d}_fig_{label}"
                panel_segmentation: dict[str, Any] = {}
                if caption_rejection:
                    panel_paths, panel_routing = [], "caption_rejected_non_chart"
                    panel_segmentation = {"reason": "caption_rejected_non_chart"}
                else:
                    try:
                        panel_paths, panel_routing = _segment_figure_panels(
                            str(figure_path),
                            panel_dir,
                            expected_panels=expected_panels,
                            diagnostics_out=panel_segmentation,
                        )
                    except Exception as exc:
                        # ##20261220 qing.zhou [PROJECT-ONLY] [BUGFIX]
                        # A failed heuristic split must degrade to the intact
                        # figure crop.  One malformed compound figure must not
                        # abort figure localization for the whole paper.
                        panel_paths, panel_routing = (
                            [figure_path],
                            "panel_segmentation_failed_keep_figure",
                        )
                        panel_segmentation = {
                            "reason": "panel_segmentation_failed_keep_figure",
                            "error": type(exc).__name__,
                        }
                selected_boxes = panel_segmentation.get("selected_boxes_pixel")
                if not isinstance(selected_boxes, list):
                    selected_boxes = []
                if len(selected_boxes) != len(panel_paths):
                    if len(panel_paths) == 1 and figure_image_size:
                        selected_boxes = [[0, 0, figure_image_size[0], figure_image_size[1]]]
                    else:
                        selected_boxes = [None for _ in panel_paths]
                panel_bboxes = _panel_bbox_records(
                    selected_boxes,
                    image_size=figure_image_size,
                    figure_bbox=render_bbox_pdf,
                    panel_routing=panel_routing,
                )
                panels = []
                for panel_index, panel_path in enumerate(panel_paths, 1):
                    try:
                        classification = _classify_panel(str(panel_path))
                    except Exception:
                        classification = {
                            "chart_type": "unknown",
                            "degraded": True,
                            "reason": "panel_classification_failed",
                        }
                    panel_geometry = (
                        panel_bboxes[panel_index - 1]
                        if panel_index - 1 < len(panel_bboxes)
                        else {}
                    )
                    panels.append(
                        {
                            "panel_id": f"{figure_id}_{panel_index}",
                            "path": str(panel_path),
                            "page": actual_page,
                            "figure_id": figure_id,
                            "figure_label": label,
                            "bbox_pixel": panel_geometry.get("bbox_pixel"),
                            "bbox_normalized": panel_geometry.get("bbox_normalized"),
                            "bbox_pdf": panel_geometry.get("bbox_pdf"),
                            "bbox_source": panel_geometry.get("bbox_source"),
                            "bbox_confidence": panel_geometry.get("bbox_confidence"),
                            "bbox_confidence_kind": panel_geometry.get(
                                "bbox_confidence_kind"
                            ),
                            "classification": classification,
                            "chart_family_hint": family_info.get("family"),
                            "chart_family_candidates": family_info.get("families"),
                        }
                    )
                figures.append(
                    {
                        "figure_id": figure_id,
                        "label": label,
                        "page": actual_page,
                        "caption": caption,
                        "path": str(figure_path),
                        "embedded_image_path": embedded_image_path,
                        "source_kind": source_kind,
                        "page_width": float(pdf_page.rect.width),
                        "page_height": float(pdf_page.rect.height),
                        "page_coordinate_system": "pdf_points_origin_top_left",
                        "figure_image_size": figure_image_size,
                        "render_bbox_pdf": render_bbox_pdf,
                        "image_bbox_pdf": image_bbox_pdf,
                        "caption_bbox_pdf": [
                            float(caption_rect.x0),
                            float(caption_rect.y0),
                            float(caption_rect.x1),
                            float(caption_rect.y1),
                        ],
                        "caption_association": {
                            "method": (
                                "same_page_nearest_raster_block"
                                if bound_image is not None
                                else "same_page_nearest_vector_region"
                            ),
                            "gap_points": (
                                round(float(caption_gap), 3)
                                if caption_gap is not None else None
                            ),
                            "confidence": _caption_binding_confidence(caption_gap),
                            "confidence_kind": "same_page_geometry_heuristic",
                        },
                        "panel_routing": panel_routing,
                        "panel_segmentation": panel_segmentation,
                        "expected_panel_count": expected_panels,
                        "chart_family": family_info.get("family"),
                        "chart_families": family_info.get("families"),
                        "chart_family_confidence": family_info.get("confidence"),
                        "chart_family_evidence": family_info.get("evidence"),
                        "caption_chart_filter": {
                            "accepted": caption_rejection is None,
                            "reason": caption_rejection,
                        },
                        "bbox": bbox,
                        "panels": panels,
                        "line_panels": [
                            panel
                            for panel in panels
                            if panel["classification"]["chart_type"] == "line_chart"
                        ],
                    }
                )

    payload = {
        "status": "ok",
        "backend": "pymupdf_fallback",
        "document_id": manifest.get("document_id"),
        "source": str(source),
        "page_filter": page,
        "query": query,
        "n_figures": len(figures),
        "figures": figures,
        "limitations": [
            "caption binding and panel splitting are heuristic without the official subfigure checkpoint",
            "OpenCV chart classification is a routing hint, not the official Qwen-VL classifier",
        ],
    }
    manifest["figures"] = figures
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return payload


def _extract_vector_figure_candidate(
    source: Path,
    figure: dict[str, Any],
    curve_count: int,
) -> dict[str, Any]:
    from matcurvs_patch.plottracer_adapter import extract_with_plottracer

    bbox = figure.get("bbox")
    page_height = float(figure.get("page_height") or 0)
    if not bbox or page_height <= 0:
        raise ValueError("vector figure has no usable PDF box")
    x0, y0, x1, y1 = [float(value) for value in bbox]
    box = [
        x0,
        page_height - y1,
        x1,
        page_height - y0,
    ]
    return extract_with_plottracer(
        str(source),
        n_curves=max(1, int(curve_count)),
        page=int(figure["page"]),
        box=box,
        timeout=180,
    )


def _find_selected_figure(
    figures: list[dict[str, Any]],
    figure_label: str | None,
    page: int | None,
) -> dict[str, Any] | None:
    candidates = figures
    if page is not None:
        candidates = [figure for figure in candidates if figure["page"] == int(page)]
    if figure_label:
        normalized = str(figure_label).strip().upper()
        normalized = re.sub(r"^(?:FIG(?:URE)?\.?\s*)", "", normalized)
        candidates = [
            figure for figure in candidates if str(figure["label"]).upper() == normalized
        ]
    if not candidates:
        return None
    return next((figure for figure in candidates if figure.get("line_panels")), candidates[0])


def _rank_figure_candidates(
    figures: list[dict[str, Any]],
    query: str,
    page_hits: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Rank only figures with accepted chart panels by intent, text and cost."""
    terms = {
        term.lower()
        for term in re.findall(
            r"[A-Za-z0-9\u4e00-\u9fff]{3,}",
            query,
        )
    }
    page_scores = {
        int(hit["page"]): float(hit.get("score") or 0.0)
        for hit in page_hits
        if hit.get("page") is not None
    }
    max_page_score = max(page_scores.values(), default=1.0) or 1.0
    strong_phrases = (
        "voltage profile",
        "energy profile",
        "as a function of",
        "capacity",
        "current density",
        "diffusivit",
        "impedance",
        "nyquist",
        "raman",
        "xrd",
        "xps",
        "intensity",
        "curve",
        "cycling",
        "charge",
        "discharge",
    )
    ranked = []
    for figure in figures:
        line_panels = figure.get("line_panels") or []
        if not line_panels:
            continue
        caption = str(figure.get("caption") or "").lower()
        overlap = sum(term in caption for term in terms)
        page_signal = (
            page_scores.get(int(figure["page"]), 0.0)
            / max_page_score
        )
        chart_phrase_hits = [
            phrase for phrase in strong_phrases if phrase in caption
        ]
        panel_cost = max(0, len(line_panels) - 1) * 0.35
        score = (
            overlap * 1.2
            + page_signal * 2.0
            + min(3, len(chart_phrase_hits))
            - panel_cost
        )
        reasons = []
        if overlap:
            reasons.append(f"caption_query_overlap={overlap}")
        if page_signal:
            reasons.append(f"page_relevance={page_signal:.3f}")
        if chart_phrase_hits:
            reasons.append(
                "chart_phrases=" + ",".join(chart_phrase_hits[:4])
            )
        reasons.append(f"line_panels={len(line_panels)}")
        ranked.append({
            "figure": figure,
            "score": round(float(score), 4),
            "reasons": reasons,
        })
    ranked.sort(
        key=lambda item: (
            item["score"],
            -int(item["figure"].get("page") or 0),
        ),
        reverse=True,
    )
    return ranked


def _figure_family_keys(figure: dict[str, Any]) -> list[str]:
    raw = figure.get("chart_families")
    if not isinstance(raw, list):
        raw = [figure.get("chart_family")]
    families = [
        normalize_chart_family(value)
        for value in raw
        if value
    ]
    return list(dict.fromkeys(families)) or ["Generic"]


def _figure_availability(figures: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return a compact, user-facing inventory of located figures."""

    return [
        {
            "label": figure.get("label"),
            "figure_label": figure.get("label"),
            "page": figure.get("page"),
            "caption": str(figure.get("caption") or "")[:300],
            "chart_family": figure.get("chart_family"),
            "chart_families": _figure_family_keys(figure),
            "chart_family_confidence": figure.get("chart_family_confidence"),
            "line_panels": len(figure.get("line_panels") or []),
        }
        for figure in figures
    ]


def _partition_figures_for_requested_family(
    figures: list[dict[str, Any]],
    requested_family: str | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Keep only figures compatible with an explicit user-requested family.

    Generic/unknown captions remain candidates because the panel OCR may still
    reveal the requested family. Figures whose captions explicitly describe a
    different family are skipped instead of being relabeled as XRD.
    """

    target = normalize_chart_family(requested_family)
    if target == "Generic":
        return figures, []
    selected: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for figure in figures:
        families = _figure_family_keys(figure)
        if target in families or families == ["Generic"]:
            selected.append(figure)
            continue
        skipped.append({
            "label": figure.get("label"),
            "figure_label": figure.get("label"),
            "page": figure.get("page"),
            "chart_families": families,
            "reason": "does_not_match_requested_family",
        })
    return selected, skipped


def _attach_panel_chart_analysis(
    panel: dict[str, Any],
    caption: str,
) -> dict[str, Any] | None:
    """Analyze one persisted panel result and propagate chart-family evidence."""

    result_file = panel.get("result_file")
    if not result_file or not Path(result_file).is_file():
        return None
    try:
        payload = json.loads(Path(result_file).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    extraction = payload.get("extraction")
    panel_data = (
        extraction.get("result")
        if isinstance(extraction, dict)
        else None
    )
    if not isinstance(panel_data, dict):
        panel_data = payload.get("result") if isinstance(payload.get("result"), dict) else {}
    chart_data = dict(panel_data)
    chart_data["caption"] = caption
    # Deliberately do not pass the user query here. A request for XRD must not
    # turn an explicitly captioned DOS/GCD panel into XRD.
    chart_analysis = analyze_chart(chart_data, "")
    payload["chart_analysis"] = chart_analysis
    Path(result_file).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default),
        encoding="utf-8",
    )
    family = str(chart_analysis.get("chart_family") or "Generic")
    panel["chart_analysis"] = chart_analysis
    panel["research_readiness"] = chart_analysis.get("research_readiness")
    panel["chart_family"] = family
    panel["chart_families"] = chart_analysis.get("chart_families") or [family]
    panel["chart_family_confidence"] = chart_analysis.get("family_confidence")
    panel["analysis_summary"] = {
        "chart_family": family,
        "family_confidence": chart_analysis.get("family_confidence"),
        "family_evidence_source": chart_analysis.get("family_evidence_source"),
        "axis_unit": chart_analysis.get("axis_unit"),
        "series": chart_analysis.get("series") or [],
        "question_tasks": (
            chart_analysis.get("question_plan") or {}
        ).get("tasks", []),
        "research_readiness_level": (
            (chart_analysis.get("research_readiness") or {}).get("level")
        ),
    }
    return chart_analysis


def extract_pdf_figure_curves(
    pdf_path: str,
    figure_label: str | None = None,
    page: int | None = None,
    curve_count: int = 0,
    count_model: str = "qwen2.5-vl-7b",
    count_verifier_model: str = "qwen3-vl-4b",
    classifier_model: str | None = "qwen3-vl-4b",
    prefer_vector_pdf: bool = True,
    count_policy: str = "interactive",
    output_dir: str | None = None,
    max_panels: int = 12,
    panel_workers: int = 1,
    figure_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract panels through the official-first hybrid and explicit fallbacks."""
    return _extract_pdf_figure_curves_impl(
        pdf_path,
        figure_label=figure_label,
        page=page,
        curve_count=curve_count,
        count_model=count_model,
        count_verifier_model=count_verifier_model,
        classifier_model=classifier_model,
        prefer_vector_pdf=prefer_vector_pdf,
        count_policy=count_policy,
        output_dir=output_dir,
        max_panels=max_panels,
        panel_workers=panel_workers,
        figure_payload=figure_payload,
    )


def _extract_pdf_figure_curves_impl(
    pdf_path: str,
    figure_label: str | None = None,
    page: int | None = None,
    curve_count: int = 0,
    count_model: str = "qwen2.5-vl-7b",
    count_verifier_model: str = "qwen3-vl-4b",
    classifier_model: str | None = "qwen3-vl-4b",
    prefer_vector_pdf: bool = True,
    count_policy: str = "interactive",
    output_dir: str | None = None,
    max_panels: int = 12,
    panel_workers: int = 1,
    figure_payload: dict[str, Any] | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Internal implementation with an optional progress callback."""

    source = Path(pdf_path)
    destination = (
        Path(output_dir) if output_dir else ROOT / "data" / "documents" / source.stem
    )
    if figure_payload is not None:
        figure = figure_payload
    else:
        located = find_pdf_figures(
            str(source), output_dir=str(destination), page=page,
            query=None, render_dpi=240,
        )
        if located.get("status") != "ok":
            return located
        figure = _find_selected_figure(
            located.get("figures", []),
            figure_label,
            page,
        )
    if figure is None:
        return {
            "status": "needs_selection",
            "message": "没有匹配到图注；请给出 figure_label 或 page",
            "available_figures": [
                {
                    "label": item["label"],
                    "page": item["page"],
                    "caption": item["caption"][:240],
                }
                for item in located.get("figures", [])
            ],
        }
    if not figure.get("line_panels"):
        return {
            "status": "needs_selection",
            "stage": "figure_selection",
            "message": "选中图未被判定为曲线图，未执行 MatCurvs",
            "selected_figure": {
                "label": figure.get("label"),
                "page": figure.get("page"),
                "caption": figure.get("caption"),
                "caption_chart_filter": figure.get("caption_chart_filter"),
            },
        }

    target_dir = destination / "curves" / figure["figure_id"]
    target_dir.mkdir(parents=True, exist_ok=True)
    candidates = figure.get("panels", [])[: max(1, int(max_panels))]
    panels = []
    classify_chart_panel = (
        _matcurvs_callable("classify_chart_panel")
        if classifier_model
        else None
    )
    for panel in candidates:
        panel = dict(panel)
        local = panel.get("classification") or {}
        local_type = str(local.get("chart_type") or "")
        local_confidence = float(local.get("confidence") or 0.0)
        if _is_line_like_chart(local_type) and local_confidence >= 0.70:
            panel["classification_source"] = "opencv_high_confidence"
            panels.append(panel)
            continue
        if not classifier_model:
            if _is_line_like_chart(local_type):
                panel["classification_source"] = "opencv_low_confidence"
                panels.append(panel)
            continue
        result = classify_chart_panel(
            image_path=panel["path"],
            model=classifier_model,
        )
        panel["vlm_classification"] = result
        chart_type = str(
            result.get("result", {}).get("chart_type", "")
        )
        if result.get("status") == "ok" and _is_line_like_chart(chart_type):
            panel["classification_source"] = f"vlm:{classifier_model}"
            panels.append(panel)
        elif result.get("status") != "ok" and _is_line_like_chart(local_type):
            panel["classification_source"] = "opencv_vlm_failed"
            panels.append(panel)
    if not panels:
        return {
            "status": "error",
            "error": "no_line_panel_detected",
            "figure": {
                "label": figure["label"],
                "page": figure["page"],
                "caption": figure["caption"],
            },
            "all_panels": figure.get("panels", []),
        }

    count_chart_curves = _matcurvs_callable("count_chart_curves")
    count_chart_curves_consensus = _matcurvs_callable(
        "count_chart_curves_consensus"
    )
    count_chart_curves_cv = _matcurvs_callable("count_chart_curves_cv")
    extract_curves = _matcurvs_callable("extract_curves")
    auto_count_requested = int(curve_count) == 0

    def process_panel(panel: dict[str, Any]) -> dict[str, Any]:
        panel_id = panel["panel_id"]
        selected_count = max(0, int(curve_count))
        count_source = "explicit"
        count_attempts = []
        cv_counted = None
        if selected_count == 0:
            if count_policy in {"exact", "analysis"}:
                with _PANEL_VLM_LOCK:
                    consensus = count_chart_curves_consensus(
                        image_path=panel["path"],
                        primary_model=count_model,
                        verifier_model=count_verifier_model,
                        selection_policy="balanced",
                    )
                consensus_result = consensus.get("result", {})
                selected_count = int(
                    consensus_result.get("curve_count") or 0
                )
                count_source = f"consensus:{count_policy}"
                for label, model_name in (
                    ("primary", count_model),
                    ("verifier", count_verifier_model),
                ):
                    attempt = consensus_result.get(label, {})
                    count_attempts.append({
                        "model": model_name,
                        "status": attempt.get("status"),
                        "curve_count": attempt.get(
                            "result", {}
                        ).get("curve_count"),
                        "latency_seconds": attempt.get(
                            "result", {}
                        ).get("latency_seconds"),
                    })
                cv_counted = {
                    "status": (
                        "ok"
                        if float(
                            consensus_result.get("cv_signal", {}).get(
                                "confidence", 0
                            )
                        ) >= 0.6
                        else "degraded"
                    ),
                    "result": consensus_result.get("cv_signal", {}),
                }
            else:
                interactive_model = (
                    count_verifier_model
                    if count_policy in {"interactive", "lr"}
                    else count_model
                )
                interactive_fallback = (
                    count_model
                    if count_policy in {"interactive", "lr"}
                    else count_verifier_model
                )
                with _PANEL_VLM_LOCK:
                    counted = count_chart_curves(
                        image_path=panel["path"],
                        model=interactive_model,
                    )
                count_attempts.append({
                    "model": interactive_model,
                    "status": counted.get("status"),
                    "curve_count": counted.get("result", {}).get("curve_count"),
                    "latency_seconds": counted.get("result", {}).get("latency_seconds"),
                })
                selected_count = int(
                    counted.get("result", {}).get("curve_count") or 0
                )
                if selected_count > 0:
                    count_source = (
                        f"lr:{interactive_model}"
                        if count_policy == "lr"
                        else f"vlm:{interactive_model}"
                    )
                elif interactive_fallback and interactive_fallback != interactive_model:
                    with _PANEL_VLM_LOCK:
                        verified = count_chart_curves(
                            image_path=panel["path"],
                            model=interactive_fallback,
                        )
                    count_attempts.append({
                        "model": interactive_fallback,
                        "status": verified.get("status"),
                        "curve_count": verified.get("result", {}).get("curve_count"),
                        "latency_seconds": verified.get("result", {}).get(
                            "latency_seconds"
                        ),
                    })
                    selected_count = int(
                        verified.get("result", {}).get("curve_count") or 0
                    )
                    if selected_count > 0:
                        count_source = f"vlm_fallback:{interactive_fallback}"
        if cv_counted is None:
            cv_counted = count_chart_curves_cv(image_path=panel["path"])
        cv_count = cv_counted.get("result", {}).get("curve_count")
        cv_confidence = float(
            cv_counted.get("result", {}).get("confidence") or 0.0
        )
        count_attempts.append({
            "model": "cv_legend_long_span_hue",
            "status": cv_counted.get("status"),
            "curve_count": cv_count,
            "confidence": cv_confidence,
        })
        if selected_count < 1 and isinstance(cv_count, int) and cv_count >= 1:
            selected_count = cv_count
            count_source = "cv_fallback"
        if selected_count < 1:
            result = {
                "status": "needs_review",
                "source": "curve_count",
                "result": {"n_curves": 0, "curves": []},
                "caveat": "自动曲线计数失败；未使用默认 K，需人工确认或提供 curve_count",
            }
        else:
            try:
                result = None
                vector_error = None
                if (
                    prefer_vector_pdf
                    and figure.get("source_kind") == "vector_render"
                    and len(panels) == 1
                ):
                    try:
                        vector = _extract_vector_figure_candidate(
                            source,
                            figure,
                            selected_count,
                        )
                        vector_curves = vector.get("curves") or []
                        if len(vector_curves) == selected_count:
                            result = {
                                "status": (
                                    "degraded"
                                    if auto_count_requested
                                    else "ok"
                                ),
                                "source": "plottracer_vector_pdf",
                                "caveat": (
                                    "直接从矢量 PDF 路径提取；"
                                    "pixel_points 为 PDF 页面坐标"
                                ),
                                "attempts": 0,
                                "result": {
                                    "n_curves": len(vector_curves),
                                    "curves": vector_curves,
                                    "coordinate_space": "real",
                                    "calibration": {
                                        "calibrated": True,
                                        "method": (
                                            "plottracer_vector_auto_axis"
                                        ),
                                        "calibration_confidence": 0.8,
                                    },
                                    "vector_pdf": vector.get(
                                        "metadata", {}
                                    ),
                                },
                            }
                    except Exception as exc:
                        vector_error = (
                            f"{type(exc).__name__}: {exc}"
                        )
                if result is None:
                    result = extract_curves(
                        image_path=panel["path"],
                        curve_count=selected_count,
                        output_id=panel_id,
                    )
                    if vector_error:
                        result.setdefault("result", {})[
                            "vector_pdf_fallback_error"
                        ] = vector_error
                result.setdefault("result", {})["count_source"] = count_source
                result["result"]["count_attempts"] = count_attempts
                if auto_count_requested:
                    result["status"] = "degraded"
                    result_reasons = result.setdefault("result", {}).setdefault(
                        "degradation_reasons",
                        [],
                    )
                    if "curve_count_unconfirmed" not in result_reasons:
                        result_reasons.append("curve_count_unconfirmed")
                    count_note = f"自动计数 K={selected_count} 未人工确认"
                    result["caveat"] = (
                        f"{count_note}；{result.get('caveat', '')}".strip("；")
                    )
            except Exception as extraction_error:
                result = {
                    "status": "error",
                    "source": "extract_curves",
                    "result": {"n_curves": 0, "curves": []},
                    "caveat": f"{type(extraction_error).__name__}: {extraction_error}",
                }

        # ##20261221 qing.zhou [PROJECT-ONLY] [GENERALIZABLE] [BUGFIX]
        # Compound PDF figures often contain illustrations next to real plots.
        # Plottracer can trace arrows/frames as curves when no quantitative
        # axis evidence exists.  Gate those panels before writing artifacts so
        # they are not mistaken for chart training data and do not leave empty
        # CSV/XLSX/overlay files behind.
        quantitative_skip, quantitative_gate = _quantitative_panel_gate(result)
        result_payload = result.get("result")
        if not isinstance(result_payload, dict):
            result_payload = {}
            result["result"] = result_payload
        raw_curve_count = len(result_payload.get("curves") or [])
        if quantitative_skip:
            result_payload["gate_raw_curves"] = list(
                result_payload.get("curves") or []
            )
            result_payload["curves"] = []
            result_payload["n_curves"] = 0
            result_payload["raw_curve_count"] = raw_curve_count
            result_payload["axis_evidence_gate"] = quantitative_gate
            result_payload["reason"] = quantitative_gate["reason"]
            result["status"] = "not_chart"
            result["review_required"] = False
            result["axis_evidence_gate"] = quantitative_gate
            result["caveat"] = (
                "未检测到可复核的数值轴刻度或轴标定，判定为非定量示意图；"
                "未生成曲线 CSV/XLSX/overlay。"
            )
        result_path = target_dir / f"{panel_id}.json"
        result_path.write_text(
            json.dumps(
                {"panel": panel, "extraction": result},
                ensure_ascii=False,
                indent=2,
                default=_json_default,
            ),
            encoding="utf-8",
        )
        csv_path = target_dir / f"{panel_id}.csv"
        excel_path = target_dir / f"{panel_id}.xlsx"
        overlay_path = target_dir / f"{panel_id}_overlay.png"
        if quantitative_skip:
            # Remove stale artifacts from an earlier run in the same output
            # directory.  Only this panel's exact generated files are touched.
            for stale_path in (csv_path, excel_path, overlay_path):
                try:
                    stale_path.unlink(missing_ok=True)
                except OSError:
                    pass
            return {
                "panel": panel,
                "status": "not_chart",
                "source": result.get("source"),
                "degradation_reasons": [],
                "result_file": str(result_path),
                "n_curves": 0,
                "raw_curve_count": raw_curve_count,
                "count_source": count_source,
                "count_attempts": count_attempts,
                "cv_count_support": {
                    "curve_count": cv_count,
                    "confidence": cv_confidence,
                    "agrees": False,
                },
                "count_review_required": False,
                "classification_source": panel.get("classification_source"),
                "count_policy": count_policy,
                "calibration": result_payload.get("calibration", {}),
                "curve_completeness": result_payload.get("curve_completeness", {}),
                "review_required": False,
                "curves": [],
                "csv_file": None,
                "excel_file": None,
                "overlay_file": None,
                "axis_evidence_gate": quantitative_gate,
                "reason": quantitative_gate["reason"],
                "caveat": result.get("caveat"),
            }
        curve_rows = []
        for series_index, curve in enumerate(result_payload.get("curves", [])):
            pixel_points = curve.get("pixel_points") or curve.get("points") or []
            real_points = curve.get("real_points") or []
            space = (
                curve.get("coordinate_space")
                or result_payload.get("coordinate_space")
                or "pixel"
            )
            normalized_points = (
                real_points
                if space in {"normalized_manual", "normalized_pixel"}
                else []
            )
            count = max(len(pixel_points), len(real_points))
            for index in range(count):
                pixel = pixel_points[index] if index < len(pixel_points) else []
                real = real_points[index] if index < len(real_points) else []
                normalized = (
                    normalized_points[index]
                    if index < len(normalized_points)
                    else []
                )
                x_value = real[0] if space == "real" and len(real) >= 2 else None
                y_value = real[1] if space == "real" and len(real) >= 2 else None
                if space == "x_real_y_pixel" and len(real) >= 1:
                    x_value = real[0]
                curve_rows.append(
                    {
                        "panel_id": panel_id,
                        "series": curve.get("label") or str(series_index + 1),
                        "pixel_x": pixel[0] if len(pixel) >= 1 else None,
                        "pixel_y": pixel[1] if len(pixel) >= 2 else None,
                        "normalized_x": (
                            normalized[0] if len(normalized) >= 1 else None
                        ),
                        "normalized_y": (
                            normalized[1] if len(normalized) >= 2 else None
                        ),
                        "x": x_value,
                        "y": y_value,
                        "coordinate_space": space,
                        "source": result.get("source"),
                    }
                )
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "panel_id",
                    "series",
                    "pixel_x",
                    "pixel_y",
                    "normalized_x",
                    "normalized_y",
                    "x",
                    "y",
                    "coordinate_space",
                    "source",
                ],
            )
            writer.writeheader()
            writer.writerows(curve_rows)
        try:
            import pandas as pd

            pd.DataFrame(curve_rows).to_excel(excel_path, index=False)
        except Exception:
            excel_path = None
        overlay_file = _save_curve_overlay(
            panel["path"],
            str(result_path),
            overlay_path,
        )
        return {
            "panel": panel,
            "status": result.get("status", "ok"),
            "source": result.get("source"),
            "degradation_reasons": _collect_degradation_reasons(
                result,
                "partial_or_degraded_extraction"
                if result.get("status", "ok") != "ok"
                else None,
            ),
            "result_file": str(result_path),
            "n_curves": result_payload.get("n_curves"),
            "raw_curve_count": raw_curve_count,
            "count_source": count_source,
            "count_attempts": count_attempts,
            "cv_count_support": {
                "curve_count": cv_count,
                "confidence": cv_confidence,
                "agrees": (
                    isinstance(cv_count, int)
                    and selected_count >= 1
                    and cv_count == selected_count
                ),
            },
            "count_review_required": auto_count_requested,
            "classification_source": panel.get("classification_source"),
            "count_policy": count_policy,
            "calibration": result_payload.get("calibration", {}),
            "curve_completeness": result_payload.get("curve_completeness", {}),
            "review_required": bool(
                result.get("review_required")
                or result_payload.get("review_required")
            ),
            "curves": result_payload.get("curves", []),
            "csv_file": str(csv_path),
            "excel_file": str(excel_path) if excel_path else None,
            "overlay_file": str(overlay_file) if overlay_file else None,
            "axis_evidence_gate": quantitative_gate,
            "caveat": result.get("caveat"),
        }

    def process_panel_guarded(panel: dict[str, Any]) -> dict[str, Any]:
        with _PDF_CURVE_SEMAPHORE:
            return process_panel(panel)

    def report_panel(
        position: int,
        total: int,
        panel: dict[str, Any],
        state: str,
        result: dict[str, Any] | None = None,
    ) -> None:
        if progress_callback is None:
            return
        payload: dict[str, Any] = {
            "figure_label": figure.get("label"),
            "page": figure.get("page"),
            "panel_id": panel.get("panel_id"),
            "panel_index": position,
            "panel_total": total,
            "state": state,
        }
        if isinstance(result, dict):
            payload["status"] = result.get("status")
            payload["n_curves"] = result.get("n_curves")
        try:
            progress_callback(payload)
        except Exception:
            # Progress reporting must never change extraction output.
            pass

    workers = max(1, min(4, int(panel_workers)))
    indexed_panels = list(enumerate(panels, 1))
    if workers == 1:
        results = []
        for position, panel in indexed_panels:
            report_panel(position, len(panels), panel, "started")
            try:
                result = process_panel_guarded(panel)
            except Exception:
                report_panel(position, len(panels), panel, "failed")
                raise
            results.append(result)
            report_panel(position, len(panels), panel, "completed", result)
    else:
        def run_panel(item: tuple[int, dict[str, Any]]) -> dict[str, Any]:
            position, panel = item
            report_panel(position, len(panels), panel, "started")
            try:
                result = process_panel_guarded(panel)
            except Exception:
                report_panel(position, len(panels), panel, "failed")
                raise
            report_panel(position, len(panels), panel, "completed", result)
            return result

        with ThreadPoolExecutor(
            max_workers=workers,
            thread_name_prefix=f"pdf-panel-{figure['figure_id']}",
        ) as executor:
            results = list(executor.map(run_panel, indexed_panels))
    chart_results = [item for item in results if item.get("status") != "not_chart"]
    not_chart_count = len(results) - len(chart_results)
    workflow_status = (
        "ok"
        if chart_results and all(item["status"] == "ok" for item in chart_results)
        else "degraded"
    )
    workflow_reasons = _collect_degradation_reasons(
        *(item.get("degradation_reasons") for item in chart_results)
    )
    if not chart_results:
        workflow_reasons = _collect_degradation_reasons(
            workflow_reasons,
            "all_panels_gated_as_non_quantitative",
        )
    if workflow_status == "degraded":
        workflow_reasons = _collect_degradation_reasons(
            workflow_reasons,
            "official_subfigure_checkpoint_missing",
            "official_foreground_checkpoint_missing",
        )
    return {
        "status": workflow_status,
        "backend": "official_first_hybrid_fallback",
        "degradation_reasons": workflow_reasons,
        "figure": {
            "figure_id": figure["figure_id"],
            "label": figure["label"],
            "page": figure["page"],
            "caption": figure["caption"],
            "source_kind": figure["source_kind"],
        },
        "panels_extracted": len(chart_results),
        "panels_evaluated": len(results),
        "panels_not_chart": not_chart_count,
        "panels": results,
        "caveat": "未复现官方 subfigure/Mask2Former checkpoint；面板与降级来源已逐项标注",
    }


def process_pdf_chart_workflow(
    pdf_path: str,
    query: str,
    figure_label: str | None = None,
    page: int | None = None,
    curve_count: int = 0,
    count_model: str = "qwen2.5-vl-7b",
    count_verifier_model: str = "qwen3-vl-4b",
    classifier_model: str | None = "qwen3-vl-4b",
    prefer_vector_pdf: bool = True,
    count_policy: str = "interactive",
    top_k: int = 5,
    material_task: str | None = None,
    analysis_args: dict[str, Any] | None = None,
    peak_model: str = "pseudo_voigt",
    series_index: int = 0,
    output_dir: str | None = None,
    pdf_backend: str = "pymupdf",
    requested_family: str | None = None,
) -> dict[str, Any]:
    # ##20261211 qing.zhou [HARD-PATH] [OFFICIAL-DIFF]
    # 这是项目侧自动选图入口。当前请求与历史问题分离解析；结构图先由 caption
    # gate 排除，再进入 panel/curve。任何 OCR 或标定失败都保留坐标状态。
    """Run PDF retrieval -> caption/page lookup -> panels -> curves -> calculation."""

    source = Path(pdf_path)
    requested_family = (
        normalize_chart_family(requested_family)
        if requested_family else None
    )
    if requested_family == "Generic":
        requested_family = None
    curve_count = max(0, min(50, int(curve_count)))
    top_k = max(1, min(50, int(top_k)))
    series_index = max(-1, min(50, int(series_index)))
    if not source.is_file():
        return {"status": "error", "error": "pdf_not_found", "path": str(source)}
    destination = (
        Path(output_dir) if output_dir else ROOT / "data" / "documents" / source.stem
    )
    if pdf_backend == "mineru":
        parsed = extract_pdf_document_mineru(
            str(source), output_dir=str(destination)
        )
        if parsed.get("status") != "ok":
            mineru_error = parsed
            parsed = extract_pdf_document(
                str(source), output_dir=str(destination)
            )
            parsed["backend_fallback"] = {
                "from": "mineru",
                "to": "pymupdf",
                "reason": mineru_error.get("error")
                or mineru_error.get("detail"),
            }
    elif pdf_backend == "docling_native":
        parsed = extract_pdf_document_docling(
            str(source), output_dir=str(destination)
        )
        if parsed.get("status") != "ok":
            docling_error = parsed
            parsed = extract_pdf_document(
                str(source), output_dir=str(destination)
            )
            parsed["backend_fallback"] = {
                "from": "docling_native",
                "to": "pymupdf",
                "reason": docling_error.get("error")
                or docling_error.get("detail"),
            }
    else:
        parsed = extract_pdf_document(str(source), output_dir=str(destination))
    if parsed.get("status") != "ok":
        return {"status": "error", "stage": "pdf_parse", "detail": parsed}
    search = search_pdf_document(
        parsed["manifest_file"], query=query, top_k=max(1, int(top_k))
    )
    page_hits = [
        {
            "page": result.get("page"),
            "score": result.get("score"),
            "snippet": str(result.get("text", ""))[:500],
        }
        for result in search.get("results", [])
        if result.get("page") is not None
    ]
    located = find_pdf_figures(
        str(source),
        output_dir=str(destination),
        page=page,
        query=None,
        render_dpi=240,
    )
    figures = located.get("figures", [])
    all_figures = list(figures)
    candidate_figures, skipped_figures = _partition_figures_for_requested_family(
        all_figures,
        requested_family,
    )
    selected = None
    ranking = []
    selection_reason = None
    if figure_label:
        selected = _find_selected_figure(candidate_figures, figure_label, page)
        selection_reason = "user_specified_figure"
    else:
        ranking = _rank_figure_candidates(candidate_figures, query, page_hits)
        if page is not None:
            page_ranking = [
                item for item in ranking
                if int(item["figure"]["page"]) == int(page)
            ]
            if page_ranking:
                ranking = page_ranking
        if ranking:
            selected = ranking[0]["figure"]
            selection_reason = "automatic_ranked_selection"
        if selected is None and page is not None:
            selected = next(
                (
                    figure for figure in candidate_figures
                    if figure["page"] == int(page)
                ),
                None,
            )
            if selected is not None:
                selection_reason = "page_fallback"
    if selected is None:
        rejected_figure = None
        if requested_family and figure_label:
            rejected_figure = _find_selected_figure(
                all_figures,
                figure_label,
                page,
            )
        selection_status = (
            "no_matching_figure" if requested_family else "no_figure"
        )
        if rejected_figure is not None and requested_family:
            rejected_families = _figure_family_keys(rejected_figure)
            message = (
                f"Figure {rejected_figure.get('label')} 的图型为 "
                f"{' / '.join(rejected_families)}，与请求图型 "
                f"{requested_family} 不匹配，未执行曲线提取"
            )
        elif requested_family:
            message = (
                f"未发现与请求图型 {requested_family} 匹配的曲线 Figure"
            )
        else:
            message = "没有匹配到可提取的曲线 Figure"
        report = {
            "status": "needs_selection",
            "stage": "figure_selection",
            "selection_status": selection_status,
            "requested_family": requested_family,
            "message": message,
            "query": query,
            "page_hits": page_hits,
            "available_figures": _figure_availability(all_figures),
            "skipped_figures": skipped_figures,
            "rejected_figure": (
                _figure_availability([rejected_figure])[0]
                if rejected_figure is not None else None
            ),
            "figures_requested": 0,
            "manifest_file": parsed["manifest_file"],
        }
        report_path = destination / "document_figure_workflow.json"
        destination.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        report["report_file"] = str(report_path)
        return report
    if not selected.get("line_panels"):
        return {
            "status": "needs_selection",
            "stage": "figure_selection",
            "selection_status": "no_line_panels",
            "requested_family": requested_family,
            "query": query,
            "message": "选中图明显是结构/示意图而非曲线图，未执行曲线提取",
            "selected_figure": {
                "label": selected.get("label"),
                "page": selected.get("page"),
                "caption": selected.get("caption"),
                "caption_chart_filter": selected.get("caption_chart_filter"),
            },
            "available_figures": _figure_availability(all_figures),
            "skipped_figures": skipped_figures,
            "manifest_file": parsed["manifest_file"],
        }

    extraction = extract_pdf_figure_curves(
        str(source),
        figure_label=selected["label"],
        page=selected["page"],
        curve_count=curve_count,
        count_model=count_model,
        count_verifier_model=count_verifier_model,
        classifier_model=classifier_model,
        prefer_vector_pdf=prefer_vector_pdf,
        count_policy=count_policy,
        output_dir=str(destination),
        max_panels=12,
    )
    from agent.chart_analyzer import analyze_chart

    for panel in extraction.get("panels", []):
        result_file = panel.get("result_file")
        if not result_file:
            continue
        if panel.get("status") == "not_chart":
            # A non-quantitative illustration is deliberately excluded from
            # chart analysis and overlay rendering.  Keep its original panel
            # image and audit JSON available, but do not emit a fake curve.
            panel_image_file = panel.get("panel", {}).get("path")
            if panel_image_file:
                panel["image_file"] = panel_image_file
            panel["chart_family"] = "NotChart"
            panel["chart_families"] = ["NotChart"]
            panel["chart_family_confidence"] = 1.0
            panel["analysis_summary"] = {
                "chart_family": "NotChart",
                "family_confidence": 1.0,
                "family_evidence_source": "quantitative_axis_evidence_gate",
                "axis_unit": None,
                "question_tasks": [],
                "research_readiness_level": "not_applicable",
            }
            panel["family_matches_request"] = False if requested_family else None
            continue
        try:
            panel_payload = json.loads(
                Path(result_file).read_text(encoding="utf-8")
            )
            panel_data = (
                panel_payload.get("extraction", {}).get("result")
                or panel_payload
            )
            panel_data = dict(panel_data)
            panel_data["caption"] = selected.get("caption")
            chart_analysis = analyze_chart(panel_data, "")
            panel["chart_analysis"] = chart_analysis
            panel["research_readiness"] = chart_analysis.get(
                "research_readiness"
            )
            panel["chart_family"] = chart_analysis.get("chart_family")
            panel["chart_families"] = chart_analysis.get("chart_families")
            panel["chart_family_confidence"] = chart_analysis.get(
                "family_confidence"
            )
            families = panel.get("chart_families") or [
                panel.get("chart_family") or "Generic"
            ]
            normalized_families = {
                normalize_chart_family(value)
                for value in families
            }
            panel["family_matches_request"] = (
                requested_family in normalized_families
                if requested_family else None
            )
            panel["analysis_summary"] = {
                "chart_family": chart_analysis.get("chart_family"),
                "family_confidence": chart_analysis.get("family_confidence"),
                "family_evidence_source": chart_analysis.get(
                    "family_evidence_source"
                ),
                "axis_unit": chart_analysis.get("axis_unit"),
                "question_tasks": chart_analysis.get(
                    "question_plan", {}
                ).get("tasks", []),
                "research_readiness_level": (
                    (chart_analysis.get("research_readiness") or {}).get("level")
                ),
            }
            panel_payload["chart_analysis"] = chart_analysis
            Path(result_file).write_text(
                json.dumps(panel_payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            panel_image_file = panel.get("panel", {}).get("path")
            if panel_image_file:
                panel["image_file"] = panel_image_file
                overlay_path = (
                    destination
                    / "overlays"
                    / f"{panel.get('panel', {}).get('panel_id', 'panel')}_overlay.png"
                )
                overlay_file = _save_curve_overlay(
                    panel_image_file,
                    result_file,
                    overlay_path,
                )
                if overlay_file:
                    panel["overlay_file"] = overlay_file
        except Exception as exc:
            panel["analysis_summary"] = {
                "error": f"{type(exc).__name__}: {exc}",
            }
    analyses = []
    if material_task:
        from mcp_servers.materials_calc import analyze_curve_file

        for panel in extraction.get("panels", []):
            result_file = panel.get("result_file")
            if not result_file or panel.get("status") == "not_chart":
                continue
            curve_total = len(panel.get("curves", []))
            if curve_total < 1:
                continue
            series_indices = (
                list(range(curve_total))
                if int(series_index) < 0
                else [int(series_index)]
            )
            for selected_series in series_indices:
                analysis = analyze_curve_file(
                    result_file,
                    task=material_task,
                    series_index=selected_series,
                    peak_model=peak_model,
                    **(analysis_args or {}),
                )
                analyses.append(
                    {
                        "panel_id": panel["panel"]["panel_id"],
                        "series_index": selected_series,
                        "curve_file": result_file,
                        "analysis": analysis,
                    }
                )
    review_items = []
    for panel in extraction.get("panels", []):
        if panel.get("status") == "not_chart":
            continue
        points_in_panel = panel.get("curves", [])
        spaces = {
            curve.get("coordinate_space")
            or ("real" if curve.get("real_points") else "pixel")
            for curve in points_in_panel
        }
        uncalibrated = bool(spaces) and any(space != "real" for space in spaces)
        calibration_confidence = float(
            panel.get("calibration", {}).get("calibration_confidence") or 0.0
        )
        low_calibration = (
            bool(spaces)
            and not uncalibrated
            and calibration_confidence < 0.60
        )
        if (
            panel.get("status") != "ok"
            or panel.get("source") == "matcurvs_lite"
            or uncalibrated
            or panel.get("count_review_required")
            or low_calibration
            or panel.get("review_required")
            or not (panel.get("curve_completeness") or {}).get("passed", True)
        ):
            reasons = []
            if panel.get("status") != "ok":
                reasons.append("partial_or_degraded_extraction")
            if panel.get("count_review_required"):
                reasons.append("automatic_curve_count_unconfirmed")
            if uncalibrated:
                reasons.append("incomplete_axis_calibration")
            if low_calibration:
                reasons.append("low_calibration_confidence")
            if panel.get("review_required"):
                reasons.append("matcurvs_review_required")
            if not (panel.get("curve_completeness") or {}).get("passed", True):
                reasons.append("incomplete_curve_trace")
            review_items.append(
                {
                    "panel_id": panel["panel"]["panel_id"],
                    "result_file": panel.get("result_file"),
                    "source": panel.get("source"),
                    "coordinate_space": sorted(spaces) or ["unknown"],
                    "calibration_confidence": calibration_confidence,
                    "curve_completeness": panel.get("curve_completeness"),
                    "reason": reasons,
                }
            )
    review_file = destination / "review_queue.json"
    review_file.write_text(
        json.dumps({"items": review_items}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    selected_rank = next(
        (
            item for item in ranking
            if item["figure"].get("figure_id")
            == selected.get("figure_id")
        ),
        None,
    )
    first_page_text = next(
        (
            str(page.get("text") or "")
            for page in parsed.get("page_text", [])
            if page.get("text")
        ),
        "",
    )
    with pymupdf.open(source) as pdf_document:
        metadata = pdf_document.metadata or {}
    document_title = (
        str(metadata.get("title") or "").strip()
        or source.stem
    )
    document_author = str(metadata.get("author") or "").strip() or None
    document_subject = str(metadata.get("subject") or "").strip() or None
    matched_panel_count = sum(
        1
        for panel in extraction.get("panels", [])
        if panel.get("family_matches_request") is True
    )
    family_mismatch = bool(
        requested_family and matched_panel_count == 0
    )
    result_payload = {
        "status": (
            "needs_selection"
            if family_mismatch else extraction.get("status")
        ),
        "degradation_reasons": _collect_degradation_reasons(
            extraction,
            *(
                panel.get("degradation_reasons")
                for panel in extraction.get("panels", [])
            ),
            "requested_figure_family_not_found"
            if family_mismatch else None,
        ),
        "workflow": [
            f"{parsed.get('backend', 'pymupdf_fallback')}_text_and_images",
            "bm25_page_retrieval",
            "caption_figure_binding",
            "compound_panel_split",
            "opencv_chart_routing",
            "official_first_hybrid_fallback",
            "optional_curve_analysis",
        ],
        "query": query,
        "requested_family": requested_family,
        "available_figures": _figure_availability(all_figures),
        "rejected_figure": (
            _figure_availability([selected])[0]
            if family_mismatch else None
        ),
        "selection_status": (
            "no_matching_panel_after_extraction"
            if family_mismatch else None
        ),
        "matched_panel_count": matched_panel_count,
        "page_hits": page_hits,
        "document_summary": {
            "title": document_title,
            "author": document_author,
            "subject": document_subject,
            "pages": parsed.get("pages"),
            "source_sha256": parsed.get("source_sha256"),
            "text_excerpt": " ".join(first_page_text.split())[:500],
        },
        "auto_selected": selection_reason == "automatic_ranked_selection",
        "selection_reason": selection_reason,
        "selection_score": selected_rank.get("score") if selected_rank else None,
        "selection_evidence": selected_rank.get("reasons", []) if selected_rank else [],
        "figure_ranking": [
            {
                "label": item["figure"]["label"],
                "page": item["figure"]["page"],
                "score": item["score"],
                "line_panels": len(item["figure"].get("line_panels", [])),
                "chart_families": _figure_family_keys(item["figure"]),
                "caption": item["figure"].get("caption", "")[:220],
                "reasons": item["reasons"],
            }
            for item in ranking[:8]
        ],
        "selected_figure": {
            "figure_id": selected.get("figure_id")
            or f"p{selected.get('page')}_f{selected.get('label')}",
            "label": selected["label"],
            "page": selected["page"],
            "caption": selected["caption"],
            "path": selected["path"],
            "image_file": selected["path"],
            "bbox": selected.get("bbox"),
            "render_bbox_pdf": selected.get("render_bbox_pdf"),
            "image_bbox_pdf": selected.get("image_bbox_pdf"),
            "caption_bbox_pdf": selected.get("caption_bbox_pdf"),
            "page_width": selected.get("page_width"),
            "page_height": selected.get("page_height"),
            "page_coordinate_system": selected.get("page_coordinate_system"),
            "figure_image_size": selected.get("figure_image_size"),
            "caption_association": selected.get("caption_association"),
            "chart_family": selected.get("chart_family"),
            "chart_families": _figure_family_keys(selected),
            "chart_family_confidence": selected.get(
                "chart_family_confidence"
            ),
            "caption_chart_filter": selected.get("caption_chart_filter"),
        },
        "skipped_figures": skipped_figures,
        "panels_extracted": extraction.get("panels_extracted"),
        "extraction": extraction,
        "analyses": analyses,
        "review_required": bool(review_items) or family_mismatch,
        "review_queue_file": str(review_file),
        "review_items": review_items,
        "manifest_file": parsed["manifest_file"],
        "caveat": (
            "页码、图注、面板和曲线来源均保留；该链路不是官方 MinerU+"
            "subfigure-YOLO+Mask2Former checkpoint 的完整复现"
        ),
    }
    panel_image_files = [
        panel.get("image_file")
        for panel in extraction.get("panels", [])
        if panel.get("image_file")
    ]
    overlay_files = [
        panel.get("overlay_file")
        for panel in extraction.get("panels", [])
        if panel.get("overlay_file")
    ]
    result_payload["panel_image_files"] = panel_image_files
    result_payload["overlay_files"] = overlay_files
    summary_file = destination / "workflow_summary.json"
    summary_file.write_text(
        json.dumps(result_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    bundle_file = destination / "pdf_chart_bundle.zip"
    with zipfile.ZipFile(
        bundle_file,
        "w",
        compression=zipfile.ZIP_DEFLATED,
    ) as archive:
        candidates = [
            selected.get("path"),
            summary_file,
            review_file,
            parsed.get("manifest_file"),
        ]
        candidates.extend(panel_image_files)
        candidates.extend(overlay_files)
        for panel in extraction.get("panels", []):
            candidates.extend([
                panel.get("result_file"),
                panel.get("csv_file"),
                panel.get("excel_file"),
            ])
        added = set()
        for candidate in candidates:
            if not candidate:
                continue
            path = Path(candidate)
            if not path.is_file() or path in added:
                continue
            added.add(path)
            try:
                arcname = path.resolve().relative_to(
                    destination.resolve()
                )
            except ValueError:
                arcname = Path(path.name)
            archive.write(path, arcname=str(arcname))
    result_payload["summary_file"] = str(summary_file)
    result_payload["bundle_file"] = str(bundle_file)
    return result_payload


def process_pdf_document_figures(
    pdf_path: str,
    pdf_backend: str = "pymupdf",
    curve_count: int = 0,
    count_model: str = "qwen2.5-vl-7b",
    count_verifier_model: str = "qwen3-vl-4b",
    classifier_model: str | None = "qwen3-vl-4b",
    prefer_vector_pdf: bool = True,
    count_policy: str = "interactive",
    max_figures: int = 12,
    output_dir: str | None = None,
    progress_file: str | None = None,
    max_workers: int = 1,
    panel_workers: int = 1,
    requested_family: str | None = None,
) -> dict[str, Any]:
    """Run the L0-L2-style chart workflow across all captioned figures in a PDF."""

    source = Path(pdf_path)
    curve_count = max(0, min(50, int(curve_count)))
    max_figures = max(1, min(50, int(max_figures)))
    max_workers = max(1, min(4, int(max_workers)))
    panel_workers = max(1, min(4, int(panel_workers)))
    requested_family = (
        normalize_chart_family(requested_family)
        if requested_family else None
    )
    if requested_family == "Generic":
        requested_family = None
    _write_workflow_progress(
        progress_file,
        stage="pdf_parse",
        progress=0.02,
        detail="开始解析 PDF",
    )
    if not source.is_file():
        return {"status": "error", "error": "pdf_not_found", "path": str(source)}
    destination = (
        Path(output_dir) if output_dir else ROOT / "data" / "documents" / source.stem
    )
    if pdf_backend == "docling_native":
        parsed = extract_pdf_document_docling(
            str(source), output_dir=str(destination)
        )
        if parsed.get("status") != "ok":
            docling_error = parsed
            parsed = extract_pdf_document(
                str(source), output_dir=str(destination)
            )
            parsed["backend_fallback"] = {
                "from": "docling_native",
                "to": "pymupdf",
                "reason": docling_error.get("error")
                or docling_error.get("detail"),
            }
    else:
        parsed = extract_pdf_document(str(source), output_dir=str(destination))
    if parsed.get("status") != "ok":
        return {"status": "error", "stage": "pdf_parse", "detail": parsed}
    _write_workflow_progress(
        progress_file,
        stage="figure_locate",
        progress=0.15,
        detail="PDF 解析完成，正在定位带图注 Figure",
    )
    located = find_pdf_figures(
        str(source), output_dir=str(destination), page=None, query=None
    )
    all_line_figures = [
        figure for figure in located.get("figures", [])
        if figure.get("line_panels")
    ]
    selected_figures, skipped_figures = _partition_figures_for_requested_family(
        all_line_figures,
        requested_family,
    )
    figures = selected_figures[: max(1, int(max_figures))]
    if not figures:
        _write_workflow_progress(
            progress_file,
            stage=(
                "no_matching_figures"
                if requested_family else "no_line_figures"
            ),
            progress=0.99,
            detail=(
                f"未发现 {requested_family} 图；其他曲线图已列出但未执行提取"
                if requested_family
                else "未发现带图注的曲线 Figure"
            ),
        )
        with pymupdf.open(source) as pdf_document:
            metadata = pdf_document.metadata or {}
        report = {
            "status": "needs_selection",
            "selection_status": (
                "no_matching_figure" if requested_family else "no_line_figures"
            ),
            "requested_family": requested_family,
            "message": (
                f"未发现与请求图型 {requested_family} 匹配的曲线 Figure"
                if requested_family
                else "No captioned line-chart figures were detected"
            ),
            "document_summary": {
                "title": (
                    str(metadata.get("title") or "").strip()
                    or source.stem
                ),
                "author": str(metadata.get("author") or "").strip() or None,
                "pages": parsed.get("pages"),
            },
            "available_figures": [
                {
                    "figure_label": figure.get("label"),
                    "page": figure.get("page"),
                    "caption": str(figure.get("caption") or "")[:240],
                    "chart_family": figure.get("chart_family"),
                    "chart_families": _figure_family_keys(figure),
                    "line_panels": len(figure.get("line_panels") or []),
                }
                for figure in all_line_figures
            ],
            "skipped_figures": skipped_figures,
            "figures_requested": 0,
            "figures": [],
            "manifest_file": parsed.get("manifest_file"),
        }
        report_path = destination / "document_figure_workflow.json"
        report_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        report["report_file"] = str(report_path)
        return report
    figures_total = len(figures)
    panels_total = sum(
        len(figure.get("line_panels") or [])
        for figure in figures
    )
    _write_workflow_progress(
        progress_file,
        stage="curve_extraction",
        progress=0.22,
        detail=f"定位到 {figures_total} 个 Figure、{panels_total} 个 panel",
        figures_total=figures_total,
        panels_total=panels_total,
    )
    completed_figures = 0
    completed_panels = 0
    panel_progress_completed = 0
    progress_counter_lock = threading.Lock()
    outputs_by_index: dict[int, dict[str, Any]] = {}

    def report_figure_panel(event: dict[str, Any]) -> None:
        nonlocal panel_progress_completed
        state = str(event.get("state") or "")
        with progress_counter_lock:
            if state in {"completed", "failed"}:
                panel_progress_completed += 1
            finished_panels = panel_progress_completed
            finished_figures = completed_figures
        figure_label = str(event.get("figure_label") or "?")
        panel_index = int(event.get("panel_index") or 0)
        panel_total = int(event.get("panel_total") or 0)
        if state == "started":
            detail = (
                f"正在提取 Figure {figure_label} · "
                f"Panel {panel_index}/{panel_total}"
            )
        elif state == "failed":
            detail = (
                f"Figure {figure_label} · Panel {panel_index}/{panel_total} "
                f"需复核；已完成 panel {min(finished_panels, panels_total)}/"
                f"{panels_total}"
            )
        else:
            detail = (
                f"Figure {figure_label} · Panel {panel_index}/{panel_total} "
                f"完成；已完成 panel {min(finished_panels, panels_total)}/"
                f"{panels_total}"
            )
        panel_ratio = (
            min(1.0, finished_panels / panels_total)
            if panels_total else 0.0
        )
        figure_ratio = (
            min(1.0, finished_figures / figures_total)
            if figures_total else 0.0
        )
        progress = 0.22 + 0.66 * max(panel_ratio, figure_ratio)
        _write_workflow_progress(
            progress_file,
            stage="curve_extraction",
            progress=progress,
            detail=detail,
            figures_completed=finished_figures,
            figures_total=figures_total,
            panels_completed=min(finished_panels, panels_total),
            panels_total=panels_total,
        )

    def process_figure(
        index: int,
        figure: dict[str, Any],
    ) -> tuple[int, dict[str, Any]]:
        try:
            extraction = _extract_pdf_figure_curves_impl(
                str(source),
                figure_label=figure["label"],
                page=figure["page"],
                curve_count=curve_count,
                count_model=count_model,
                count_verifier_model=count_verifier_model,
                classifier_model=classifier_model,
                prefer_vector_pdf=prefer_vector_pdf,
                count_policy=count_policy,
                output_dir=str(destination),
                panel_workers=panel_workers,
                figure_payload=figure,
                progress_callback=report_figure_panel,
            )
        except Exception as exc:
            extraction = {
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
                "panels": [],
            }
        for panel in extraction.get("panels", []):
            if panel.get("status") == "not_chart":
                panel["chart_family"] = "NotChart"
                panel["chart_families"] = ["NotChart"]
                panel["chart_family_confidence"] = 1.0
                panel["analysis_summary"] = {
                    "chart_family": "NotChart",
                    "family_confidence": 1.0,
                    "family_evidence_source": "quantitative_axis_evidence_gate",
                    "axis_unit": None,
                    "question_tasks": [],
                    "research_readiness_level": "not_applicable",
                }
                continue
            _attach_panel_chart_analysis(
                panel,
                str(figure.get("caption") or ""),
            )

        panel_summaries = []
        for panel in extraction.get("panels", []):
            panel_data = panel.get("panel") or {}
            calibration = panel.get("calibration") or {}
            curves = panel.get("curves") or []
            coordinate_spaces = sorted({
                str(
                    curve.get("coordinate_space")
                    or panel.get("coordinate_space")
                    or calibration.get("coordinate_space")
                    or "unknown"
                )
                for curve in curves
                if isinstance(curve, dict)
            })
            if not coordinate_spaces and calibration.get("coordinate_space"):
                coordinate_spaces = [str(calibration["coordinate_space"])]
            chart_family = str(panel.get("chart_family") or "Generic")
            warnings: list[str] = []
            panel_status = str(panel.get("status") or "ok")
            if panel_status == "not_chart":
                warnings.append("nonquantitative_panel_gate")
            elif panel_status != "ok":
                warnings.append("partial_or_degraded_extraction")
            if (
                panel_status != "not_chart"
                and calibration
                and not calibration.get("calibrated", False)
            ):
                warnings.append(
                    str(
                        calibration.get("reason")
                        or calibration.get("y_axis_failure")
                        or "axis_not_calibrated"
                    )
                )
            if panel.get("count_review_required"):
                warnings.append("automatic_curve_count_unconfirmed")
            if (
                figure.get("expected_panel_count")
                and int(extraction.get("panels_extracted") or 0)
                != int(figure["expected_panel_count"])
            ):
                warnings.append("panel_count_mismatch")
            family_match = None
            if requested_family:
                families = panel.get("chart_families") or [chart_family]
                normalized = {
                    normalize_chart_family(value)
                    for value in families
                }
                family_match = (
                    requested_family in normalized
                )
            panel_summaries.append({
                "panel_id": panel_data.get("panel_id"),
                "figure_id": figure.get("figure_id")
                or f"p{figure.get('page')}_f{figure.get('label')}",
                "panel_image_file": panel_data.get("path"),
                "bbox_pixel": panel_data.get("bbox_pixel"),
                "bbox_normalized": panel_data.get("bbox_normalized"),
                "bbox_pdf": panel_data.get("bbox_pdf"),
                "bbox_source": panel_data.get("bbox_source"),
                "bbox_confidence": panel_data.get("bbox_confidence"),
                "bbox_confidence_kind": panel_data.get(
                    "bbox_confidence_kind"
                ),
                "overlay_file": panel.get("overlay_file"),
                "source": panel.get("source"),
                "status": panel_status,
                "raw_curve_count": panel.get("raw_curve_count"),
                "n_curves": panel.get("n_curves"),
                "chart_family": chart_family,
                "chart_families": panel.get("chart_families") or [chart_family],
                "chart_family_confidence": panel.get(
                    "chart_family_confidence"
                ),
                "family_matches_request": family_match,
                "coordinate_spaces": coordinate_spaces,
                "axis_calibrated": bool(calibration.get("calibrated")),
                "calibration_confidence": calibration.get(
                    "calibration_confidence"
                ),
                "calibration_reason": calibration.get("reason"),
                "axis_source": (
                    (calibration.get("axis_detection") or {}).get(
                        "selected_source"
                    )
                ),
                "analysis_summary": panel.get("analysis_summary"),
                "axis_evidence_gate": panel.get("axis_evidence_gate"),
                "reason": panel.get("reason"),
                "warnings": list(dict.fromkeys(warnings)),
                "degradation_reasons": _collect_degradation_reasons(
                    None
                    if panel_status == "not_chart"
                    else panel.get("degradation_reasons"),
                    "partial_or_degraded_extraction"
                    if panel_status not in {"ok", "not_chart"} else None,
                ),
                "review_required": (
                    False if panel_status == "not_chart" else panel.get("review_required")
                ),
                "curve_completeness": panel.get(
                    "curve_completeness"
                ),
                "result_file": panel.get("result_file"),
                "csv_file": panel.get("csv_file"),
                "excel_file": panel.get("excel_file"),
            })
        return index, {
            "figure_id": figure.get("figure_id")
            or f"p{figure.get('page')}_f{figure.get('label')}",
            "figure_label": figure["label"],
            "page": figure["page"],
            "caption": figure["caption"],
            "figure_image_file": figure.get("path"),
            "bbox": figure.get("bbox"),
            "render_bbox_pdf": figure.get("render_bbox_pdf"),
            "image_bbox_pdf": figure.get("image_bbox_pdf"),
            "caption_bbox_pdf": figure.get("caption_bbox_pdf"),
            "page_width": figure.get("page_width"),
            "page_height": figure.get("page_height"),
            "page_coordinate_system": figure.get("page_coordinate_system"),
            "figure_image_size": figure.get("figure_image_size"),
            "caption_association": figure.get("caption_association"),
            "chart_family": figure.get("chart_family"),
            "chart_families": _figure_family_keys(figure),
            "expected_panel_count": figure.get("expected_panel_count"),
            "panel_routing": figure.get("panel_routing"),
            "panel_count_mismatch": bool(
                figure.get("expected_panel_count")
                and int(extraction.get("panels_extracted") or 0)
                != int(figure["expected_panel_count"])
            ),
            "status": extraction.get("status"),
            "degradation_reasons": _collect_degradation_reasons(
                extraction,
                *(
                    panel.get("degradation_reasons")
                    for panel in panel_summaries
                ),
                "partial_or_degraded_extraction"
                if extraction.get("status") != "ok" else None,
            ),
            "error": (
                extraction.get("error")
                if extraction.get("status") == "error"
                else None
            ),
            "panels_extracted": extraction.get("panels_extracted"),
            "panels": panel_summaries,
        }

    if max_workers == 1:
        for index, figure in enumerate(figures):
            output_index, output = process_figure(index, figure)
            outputs_by_index[output_index] = output
            completed_figures += 1
            completed_panels += len(output.get("panels") or [])
            _write_workflow_progress(
                progress_file,
                stage="curve_extraction",
                progress=0.22 + 0.66 * max(
                    completed_figures / max(1, figures_total),
                    completed_panels / max(1, panels_total),
                ),
                detail=(
                    f"Figure {figure['label']} 完成；"
                    f"panel {completed_panels}/{panels_total}"
                ),
                figures_completed=completed_figures,
                figures_total=figures_total,
                panels_completed=completed_panels,
                panels_total=panels_total,
            )
    else:
        with ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="pdf-figure",
        ) as executor:
            futures = {
                executor.submit(process_figure, index, figure): figure
                for index, figure in enumerate(figures)
            }
            for future in as_completed(futures):
                output_index, output = future.result()
                figure = futures[future]
                outputs_by_index[output_index] = output
                completed_figures += 1
                completed_panels += len(output.get("panels") or [])
                _write_workflow_progress(
                    progress_file,
                    stage="curve_extraction",
                    progress=0.22 + 0.66 * max(
                        completed_figures / max(1, figures_total),
                        completed_panels / max(1, panels_total),
                    ),
                    detail=(
                        f"Figure {figure['label']} 完成；"
                        f"panel {completed_panels}/{panels_total}"
                    ),
                    figures_completed=completed_figures,
                    figures_total=figures_total,
                    panels_completed=completed_panels,
                    panels_total=panels_total,
                )
    outputs = [
        outputs_by_index[index]
        for index in range(figures_total)
    ]
    _write_workflow_progress(
        progress_file,
        stage="report",
        progress=0.93,
        detail="曲线提取完成，正在生成报告和产物",
        figures_completed=figures_total,
        figures_total=figures_total,
        panels_completed=completed_panels,
        panels_total=panels_total,
    )
    first_page_text = next(
        (
            str(page.get("text") or "")
            for page in parsed.get("page_text", [])
            if page.get("text")
        ),
        "",
    )
    with pymupdf.open(source) as pdf_document:
        metadata = pdf_document.metadata or {}
    matched_panel_count = sum(
        1
        for output in outputs
        for panel in output.get("panels", [])
        if panel.get("family_matches_request") is True
    )
    family_mismatch = bool(
        requested_family and matched_panel_count == 0
    )
    extraction_degraded = any(
        figure.get("status") != "ok" for figure in outputs
    )
    report = {
        "status": (
            "needs_selection"
            if family_mismatch
            else "degraded" if extraction_degraded else "ok"
        ),
        "degradation_reasons": _collect_degradation_reasons(
            *(figure.get("degradation_reasons") for figure in outputs),
            "requested_family_not_found" if family_mismatch else None,
            "partial_or_degraded_extraction"
            if extraction_degraded else None,
        ),
        "selection_status": (
            "no_matching_panel_after_extraction"
            if family_mismatch else None
        ),
        "requested_family": requested_family,
        "matched_panel_count": matched_panel_count,
        "available_figures": _figure_availability(all_line_figures),
        "rejected_candidates": (
            [
                {
                    "figure_label": output.get("figure_label"),
                    "page": output.get("page"),
                    "chart_families": output.get("chart_families"),
                    "panels_extracted": output.get("panels_extracted"),
                }
                for output in outputs
            ]
            if family_mismatch else []
        ),
        "review_required": any(
            panel.get("status") != "not_chart"
            and (
                panel.get("review_required")
                or panel.get("status") != "ok"
            )
            for figure in outputs
            for panel in figure.get("panels", [])
        ) or family_mismatch,
        "source": str(source),
        "pdf_backend": pdf_backend,
        "document_summary": {
            "title": (
                str(metadata.get("title") or "").strip()
                or source.stem
            ),
            "author": str(metadata.get("author") or "").strip() or None,
            "pages": parsed.get("pages"),
            "text_excerpt": " ".join(first_page_text.split())[:1200],
        },
        "figures_requested": len(figures),
        "figures_skipped_by_family": len(skipped_figures),
        "skipped_figures": skipped_figures,
        "figures": outputs,
        "figure_image_files": [
            output.get("figure_image_file")
            for output in outputs
            if output.get("figure_image_file")
        ],
        "panel_image_files": [
            panel.get("panel_image_file")
            for output in outputs
            for panel in output.get("panels", [])
            if panel.get("panel_image_file")
        ],
        "overlay_files": [
            panel.get("overlay_file")
            for output in outputs
            for panel in output.get("panels", [])
            if panel.get("overlay_file")
        ],
        "manifest_file": parsed.get("manifest_file"),
        "caveat": "Uses the local non-official subfigure/foreground fallback chain",
    }
    report_path = destination / "document_figure_workflow.json"
    report_path.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
            default=_json_default,
        ),
        encoding="utf-8",
    )
    report["report_file"] = str(report_path)
    _write_workflow_progress(
        progress_file,
        stage="completed",
        progress=0.99,
        detail="PDF 批量图表工作流完成",
        figures_completed=figures_total,
        figures_total=figures_total,
        panels_completed=completed_panels,
        panels_total=panels_total,
    )
    return report


def process_paper(
    pdf_path: str,
    output_dir: str | None = None,
    mode: str = "auto",
    figure_label: str | None = None,
    page: int | None = None,
    requested_family: str | None = None,
    material_task: str | None = None,
    max_figures: int = 12,
    extract_recipe: bool | None = None,
    pdf_backend: str = "pymupdf",
    max_workers: int = 1,
    panel_workers: int = 1,
    progress_file: str | None = None,
) -> dict[str, Any]:
    """Run the unified paper workflow (summary, figures, curves and recipe)."""

    from agent.paper_processor import process_paper as run_paper_workflow

    return run_paper_workflow(
        pdf_path=pdf_path,
        output_dir=output_dir,
        mode=mode,
        figure_label=figure_label,
        page=page,
        requested_family=requested_family,
        material_task=material_task,
        max_figures=max_figures,
        extract_recipe=extract_recipe,
        pdf_backend=pdf_backend,
        max_workers=max_workers,
        panel_workers=panel_workers,
        progress_file=progress_file,
    )


mcp = make_server("materials-document")
register_tools(mcp, {
    "extract_pdf_document": extract_pdf_document,
    "extract_pdf_recipe": extract_pdf_recipe,
    "extract_pdf_document_mineru": extract_pdf_document_mineru,
    "extract_pdf_document_docling": extract_pdf_document_docling,
    "search_pdf_document": search_pdf_document,
    "find_pdf_figures": find_pdf_figures,
    "extract_pdf_figure_curves": extract_pdf_figure_curves,
    "process_pdf_chart_workflow": process_pdf_chart_workflow,
    "process_pdf_document_figures": process_pdf_document_figures,
    "process_paper": process_paper,
})

if __name__ == "__main__":
    run_stdio(mcp)
