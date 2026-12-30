"""Unified paper-level workflow for PDF parsing, figures, curves and recipes.

##20261216 qing.zhou [PROJECT-ONLY] [OFFICIAL-DIFF]
Official MatCurvs only covers chart image extraction.  This module adds a
thin paper-level orchestration layer: parse a PDF once where possible, build a
canonical paper record, route expensive figure/curve analysis only when asked,
and keep a compact answer separate from detailed artifacts.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agent.paper_brief import build_paper_brief
from agent.paper_experiment_graph import build_paper_experiment_graph


ROOT = Path(__file__).resolve().parents[1]
PAPER_SCHEMA_VERSION = "materials-agent/paper/v1"
REVIEW_SCHEMA_VERSION = "materials-agent/paper-review/v1"
VALID_MODES = {"auto", "summary", "figures", "full", "figure", "recipe"}
_MAX_SECTION_EXCERPT = 500
_MAX_ABSTRACT_CHARS = 3000
_MAX_KEY_POINTS = 5
_MAX_CATALOG_FIGURES = 80
_PROGRESS_WRITE_LOCK = threading.Lock()

_MANUSCRIPT_TITLE_RE = re.compile(
    r"(?:\b\d+\.\.\d+\b|"
    r"^[a-z]{1,6}[-_]?\d{4,}(?:\b|[-_])|"
    r"\.(?:pdf|docx?|tex|indd)$)",
    re.IGNORECASE,
)
_NON_TITLE_LINE_RE = re.compile(
    r"^(?:doi\s*:|https?://|www\.|journal\b|volume\b|vol\.|"
    r"research article$|article$|communication$|open access$|"
    r"received\b|accepted\b|published\b|copyright\b|©)",
    re.IGNORECASE,
)
_AFFILIATION_RE = re.compile(
    r"\b(?:university|institute|laboratory|department|academy|"
    r"school|college|center|centre)\b",
    re.IGNORECASE,
)

_JOURNAL_INLINE_RE = re.compile(
    r"(?i)^\s*(?:the\s+)?("
    r"journal of [a-z][a-z0-9&:,'()\- ]{3,70}?"
    r"|nature [a-z][a-z0-9&:,'()\- ]{1,40}"
    r"|science advances|materials today|matter|small|chemsuschem|chemistryselect"
    r"|acs [a-z][a-z0-9&:,'()\- ]{2,60}"
    r"|advanced [a-z][a-z0-9&:,'()\- ]{2,50}"
    r"|[a-z][a-z0-9&:,'()\- ]{2,55}\s+(?:communications|letters|reviews)"
    r")(?=\s*(?:$|\d|vol\.?|volume|www\.|https?://|\(|,))",
    re.IGNORECASE,
)

_HEADING_RE = re.compile(
    r"^\s*(?:\d+(?:\.\d+)*\.?\s*)?("
    r"abstract|introduction|background|"
    r"experimental(?: section| details)?|materials? and methods?|"
    r"methods?|synthesis(?: and characterization)?|"
    r"results?(?: and discussion)?|discussion|conclusions?|"
    r"references|acknowledg(?:e)?ments?|"
    r"摘要|引言|实验(?:部分|方法)?|结果(?:与讨论)?|讨论|结论|参考文献|致谢"
    r")\s*$",
    re.IGNORECASE,
)
_CANONICAL_SECTION = {
    "abstract": "Abstract",
    "摘要": "Abstract",
    "introduction": "Introduction",
    "background": "Introduction",
    "引言": "Introduction",
    "experimental": "Methods",
    "experimental section": "Methods",
    "experimental details": "Methods",
    "experimental部分": "Methods",
    "experimental方法": "Methods",
    "material and methods": "Methods",
    "materials and methods": "Methods",
    "materials and method": "Methods",
    "method": "Methods",
    "methods": "Methods",
    "synthesis": "Methods",
    "synthesis and characterization": "Methods",
    "实验": "Methods",
    "实验部分": "Methods",
    "实验方法": "Methods",
    "result": "Results",
    "results": "Results",
    "results and discussion": "Results and Discussion",
    "结果": "Results",
    "结果与讨论": "Results and Discussion",
    "discussion": "Discussion",
    "讨论": "Discussion",
    "conclusion": "Conclusion",
    "conclusions": "Conclusion",
    "结论": "Conclusion",
    "references": "References",
    "参考文献": "References",
    "acknowledgement": "Acknowledgements",
    "acknowledgements": "Acknowledgements",
    "acknowledgment": "Acknowledgements",
    "acknowledgments": "Acknowledgements",
    "致谢": "Acknowledgements",
}
_KEY_POINT_TERMS = (
    "material", "battery", "cathode", "anode", "electrode", "catalyst",
    "synthes", "structure", "performance", "capacity", "voltage", "current",
    "stable", "stability", "conduct", "energy", "mechanism", "result",
    "show", "demonstrat", "conclude", "improve", "increase", "decrease",
    "材料", "电池", "催化", "合成", "结构", "性能", "容量", "稳定", "机理",
    "结果表明", "结论",
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _write_progress(
    progress_file: str | None,
    *,
    stage: str,
    progress: float,
    detail: str = "",
    **extra: Any,
) -> None:
    if not progress_file:
        return
    path = Path(progress_file)
    updated_at = _now()
    value = round(max(0.0, min(0.99, float(progress))), 4)
    with _PROGRESS_WRITE_LOCK:
        history: list[dict[str, Any]] = []
        if not (stage == "paper_parse" and value <= 0.05) and path.is_file():
            try:
                previous = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(previous, dict) and isinstance(previous.get("stage_history"), list):
                    history = [
                        item for item in previous["stage_history"]
                        if isinstance(item, dict)
                    ][-23:]
            except (OSError, json.JSONDecodeError):
                history = []
        entry = {
            "stage": stage,
            "detail": detail,
            "progress": value,
            "updated_at": updated_at,
        }
        for key, raw_value in extra.items():
            if raw_value not in {None, ""}:
                entry[key] = raw_value
        signature = lambda item: tuple(
            item.get(key)
            for key in (
                "stage",
                "detail",
                "progress",
                "figures_completed",
                "figures_total",
                "panels_completed",
                "panels_total",
            )
        )
        if not history or signature(history[-1]) != signature(entry):
            history.append(entry)
        payload = {
            "stage": stage,
            "label": detail,
            "detail": detail,
            "progress": value,
            "updated_at": updated_at,
            "stage_history": history[-24:],
        }
        payload.update({
            key: value
            for key, value in entry.items()
            if key not in {"stage", "detail", "progress", "updated_at"}
        })
        try:
            _write_json(path, payload)
        except OSError:
            # Progress must never break the scientific result.
            return


def _workflow_progress_detail(
    payload: dict[str, Any],
    *,
    figures_completed: int = 0,
    figures_total: int = 0,
    panels_completed: int = 0,
    panels_total: int = 0,
) -> str:
    detail = str(payload.get("detail") or "").strip()
    if detail:
        return detail
    stage = str(payload.get("stage") or "")
    if stage == "pdf_parse":
        return "正在解析 PDF 正文与页面结构"
    if stage == "figure_locate":
        return "正在定位带图注的 Figure"
    if stage == "curve_extraction":
        parts = ["正在提取论文图表曲线"]
        if figures_total:
            parts.append(f"Figure {figures_completed}/{figures_total}")
        if panels_total:
            parts.append(f"panel {panels_completed}/{panels_total}")
        return "；".join(parts)
    if stage == "report":
        return "曲线提取完成，正在汇总论文图表"
    if stage == "completed":
        return "PDF 图表工作流完成，正在整理论文摘要"
    return "正在处理论文图表"


def _bridge_workflow_progress(
    inner_file: Path,
    outer_progress_file: str | None,
    *,
    progress_start: float = 0.06,
    progress_end: float = 0.84,
) -> tuple[threading.Event, threading.Thread, Any]:
    """Mirror inner PDF workflow progress into the paper-level progress file."""
    stopped = threading.Event()
    last_signature: list[Any] = [None]

    def consume() -> None:
        if not inner_file.is_file():
            return
        try:
            payload = json.loads(inner_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        if not isinstance(payload, dict):
            return
        try:
            internal = max(0.0, min(1.0, float(payload.get("progress") or 0.0)))
        except (TypeError, ValueError):
            internal = 0.0
        figures_completed = max(0, int(payload.get("figures_completed") or 0))
        figures_total = max(0, int(payload.get("figures_total") or 0))
        panels_completed = max(0, int(payload.get("panels_completed") or 0))
        panels_total = max(0, int(payload.get("panels_total") or 0))
        stage = str(payload.get("stage") or "figure_workflow")
        detail = _workflow_progress_detail(
            payload,
            figures_completed=figures_completed,
            figures_total=figures_total,
            panels_completed=panels_completed,
            panels_total=panels_total,
        )
        signature = (
            stage,
            detail,
            internal,
            figures_completed,
            figures_total,
            panels_completed,
            panels_total,
        )
        if signature == last_signature[0]:
            return
        last_signature[0] = signature
        mapped = progress_start + (progress_end - progress_start) * internal
        _write_progress(
            outer_progress_file,
            stage=stage,
            progress=mapped,
            detail=detail,
            figures_completed=figures_completed,
            figures_total=figures_total,
            panels_completed=panels_completed,
            panels_total=panels_total,
        )

    def watch() -> None:
        while not stopped.is_set():
            consume()
            stopped.wait(0.15)

    worker = threading.Thread(
        target=watch,
        name=f"paper-progress-bridge-{inner_file.stem}",
        daemon=True,
    )
    worker.start()
    return stopped, worker, consume


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative(path: Any, destination: Path) -> str | None:
    if not path:
        return None
    candidate = Path(str(path))
    try:
        return str(candidate.resolve().relative_to(destination.resolve()))
    except (OSError, ValueError):
        return str(candidate)


def _left_truncate(text: str, limit: int) -> str:
    value = " ".join(str(text or "").split()).strip()
    if len(value) <= limit:
        return value
    return value[: max(0, limit - 1)].rstrip() + "…"


_FIGURE_GEOMETRY_KEYS = (
    "bbox",
    "render_bbox_pdf",
    "image_bbox_pdf",
    "caption_bbox_pdf",
    "page_width",
    "page_height",
    "page_coordinate_system",
    "figure_image_size",
    "caption_association",
)

_PANEL_GEOMETRY_KEYS = (
    "bbox_pixel",
    "bbox_normalized",
    "bbox_pdf",
    "bbox_source",
    "bbox_confidence",
    "bbox_confidence_kind",
)


def _copy_geometry(source: dict[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
    """Copy optional geometry without inventing values for legacy artifacts."""

    return {key: source.get(key) for key in keys if key in source}


def _load_json(path: str | Path | None) -> dict[str, Any]:
    if not path:
        return {}
    candidate = Path(str(path))
    if not candidate.is_file():
        return {}
    try:
        payload = json.loads(candidate.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _read_pdf_metadata(source: Path) -> dict[str, Any]:
    try:
        import pymupdf

        with pymupdf.open(source) as document:
            return dict(document.metadata or {})
    except Exception:
        return {}


def _suspicious_title(value: str, source: Path | None = None) -> bool:
    title = " ".join(str(value or "").split()).strip()
    if not title or len(title) < 4:
        return True
    if source is not None and title.lower() == source.stem.lower():
        return True
    if title.lower() in {"untitled", "document", "paper", "manuscript"}:
        return True
    if _MANUSCRIPT_TITLE_RE.search(title):
        return True
    return not bool(re.search(r"[A-Za-z\u4e00-\u9fff]", title))


def _join_title_lines(parts: list[str]) -> str:
    title = ""
    for raw in parts:
        part = " ".join(raw.split()).strip()
        if not part:
            continue
        if title and title.endswith(("-", "‐", "‑")):
            title = title[:-1] + part
        else:
            title = f"{title} {part}".strip()
    return title.strip(" .;:：")


def _title_from_pdf_fonts(source: Path) -> str | None:
    """Read the largest-font text block on page one as a title fallback.

    Publisher PDFs often store a manuscript slug (for example
    ``ja5b07792 1..8``) in PDF metadata while the visible title is text on
    page one.  Font size is a stronger signal than fixed line positions.
    """

    try:
        import pymupdf

        with pymupdf.open(source) as document:
            if len(document) == 0:
                return None
            page = document[0]
            raw = page.get_text("dict")
            candidates: list[tuple[float, str]] = []
            page_height = float(page.rect.height or 1.0)
            for block in raw.get("blocks", []):
                if block.get("type") != 0:
                    continue
                for line in block.get("lines", []):
                    spans = line.get("spans", [])
                    text = " ".join(
                        "".join(str(span.get("text") or "") for span in spans).split()
                    )
                    if len(text) < 4 or not re.search(r"[A-Za-z\u4e00-\u9fff]", text):
                        continue
                    bbox = line.get("bbox") or block.get("bbox") or (0, 0, 0, 0)
                    if float(bbox[1] or 0.0) > page_height * 0.68:
                        continue
                    size = max(
                        (float(span.get("size") or 0.0) for span in spans),
                        default=0.0,
                    )
                    if size >= 7.0:
                        candidates.append((size, text))
            if not candidates:
                return None
            largest = max(size for size, _ in candidates)
            title_lines: list[str] = []
            for size, text in candidates:
                if size < largest - 1.0:
                    continue
                if _NON_TITLE_LINE_RE.match(text) or "abstract" in text.lower():
                    if title_lines:
                        break
                    continue
                title_lines.append(text)
                if len(title_lines) >= 5:
                    break
            title = _join_title_lines(title_lines)
            if 12 <= len(title) <= 500 and not _suspicious_title(title):
                return title
    except Exception:
        return None
    return None


def _title_from_page_text(page_text: list[dict[str, Any]]) -> str | None:
    first_page = next(
        (str(item.get("text") or "") for item in page_text if item.get("text")),
        "",
    )
    lines = [" ".join(line.split()) for line in first_page.splitlines() if line.strip()]
    collected: list[str] = []
    for line in lines[:14]:
        lowered = line.lower()
        if lowered.startswith("abstract") or lowered.startswith("摘要"):
            break
        if _NON_TITLE_LINE_RE.match(line) or "@" in line:
            continue
        if _AFFILIATION_RE.search(line):
            break
        # Author rows usually combine affiliation symbols or multiple commas.
        if re.search(r"[†‡§∥¶]", line) or line.count(",") >= 2:
            break
        if len(line) > 220:
            continue
        collected.append(line)
        if len(collected) >= 4:
            break
    title = _join_title_lines(collected)
    if 8 <= len(title) <= 500 and not _suspicious_title(title):
        return title
    return None


def _resolve_document_title(
    source: Path,
    metadata: dict[str, Any],
    page_text: list[dict[str, Any]],
) -> str:
    metadata_title = " ".join(str(metadata.get("title") or "").split()).strip()
    if metadata_title and not _suspicious_title(metadata_title, source):
        return metadata_title
    visible_title = _title_from_pdf_fonts(source) or _title_from_page_text(page_text)
    if visible_title and not _suspicious_title(visible_title, source):
        return visible_title
    return metadata_title or source.stem


def _page_text_from(payload: dict[str, Any], source: Path, destination: Path) -> list[dict[str, Any]]:
    pages = payload.get("page_text")
    if isinstance(pages, list) and pages:
        return [
            {"page": int(item.get("page") or index), "text": str(item.get("text") or "")}
            for index, item in enumerate(pages, 1)
            if isinstance(item, dict)
        ]
    manifest = _load_json(payload.get("manifest_file"))
    if not manifest:
        manifest = _load_json(destination / "document.json")
    pages = manifest.get("page_text")
    if isinstance(pages, list):
        return [
            {"page": int(item.get("page") or index), "text": str(item.get("text") or "")}
            for index, item in enumerate(pages, 1)
            if isinstance(item, dict)
        ]
    return [{"page": 1, "text": source.stem}]


def _normalize_heading(value: str) -> str | None:
    key = " ".join(str(value or "").strip().lower().split())
    if key in _CANONICAL_SECTION:
        return _CANONICAL_SECTION[key]
    if key.startswith("experimental"):
        return "Methods"
    if key.startswith("materials and method"):
        return "Methods"
    if key.startswith("result"):
        return "Results and Discussion" if "discussion" in key else "Results"
    if key.startswith("conclusion"):
        return "Conclusion"
    if key.startswith("acknowledg"):
        return "Acknowledgements"
    return None


def _extract_abstract(page_text: list[dict[str, Any]], full_text: str) -> str | None:
    head = "\n".join(str(item.get("text") or "") for item in page_text[:3])
    # ##20261220 qing.zhou [PROJECT-ONLY] [QUALITY]
    # Prefer a standalone ABSTRACT/SUMMARY heading.  In journal layouts the
    # first "abstract" occurrence is often "Graphical abstract", followed by
    # highlights and author affiliations; using that occurrence made the
    # bilingual brief look like raw English front matter.
    markers = (
        re.compile(r"(?im)^[ \t]*(?:abstract|summary)\s*[:：.\-]?\s*"),
        re.compile(r"(?is)(?<!graphical )\babstract\b\s*[:：.\-]?\s*"),
        re.compile(r"(?im)^[ \t]*摘要\s*[:：]?\s*"),
    )
    cutoffs = re.compile(
        r"(?im)^\s*(?:keywords?|关键词|introduction|1[\.\s]+introduction|"
        r"引言|open access|received|accepted|©|copyright)\b"
    )
    for marker in markers:
        match = marker.search(head)
        if not match:
            continue
        tail = head[match.end(): match.end() + 6500]
        cutoff = cutoffs.search(tail)
        candidate = tail[: cutoff.start()] if cutoff else tail
        normalized = " ".join(candidate.split())
        # Some journal PDFs put a short/truncated summary before a repeated,
        # complete abstract block.  If the same opening phrase appears later
        # in the candidate window, keep the later, complete copy.
        opening = " ".join(normalized.split()[:8])
        if len(opening) >= 40:
            later = normalized.rfind(opening)
            if later > 120:
                normalized = normalized[later:]
        # De-hyphenate words broken at line endings while restoring common
        # scientific compounds whose own hyphen was legitimately present.
        normalized = re.sub(
            r"(?<=[A-Za-z])-\s+(?=[a-z])",
            "",
            normalized,
        )
        for compound in (
            "closed-loop", "multi-agent", "multi-scale", "decision-making",
            "water-stable", "cross-domain", "high-throughput", "large-scale",
            "room-temperature", "solid-state", "long-term", "short-term",
            "real-time", "first-principles", "in-situ", "ex-situ",
        ):
            normalized = normalized.replace(compound.replace("-", ""), compound)
        value = _left_truncate(normalized, _MAX_ABSTRACT_CHARS)
        if len(value) >= 80:
            return value
    if not full_text.strip():
        return None
    lines = [line.strip() for line in full_text.splitlines() if line.strip()]
    # Skip a possible title line and keep the first substantial paragraph.
    candidate = " ".join(lines[1:8]) if len(lines) > 1 else lines[0]
    return _left_truncate(candidate, 1200) or None


def _extract_sections(page_text: list[dict[str, Any]]) -> list[dict[str, Any]]:
    sections: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for page in page_text:
        page_number = int(page.get("page") or 0)
        for raw_line in str(page.get("text") or "").splitlines():
            line = " ".join(raw_line.split()).strip()
            if not line:
                continue
            heading = None
            if len(line) <= 96:
                match = _HEADING_RE.match(line)
                if match:
                    heading = _normalize_heading(match.group(1))
            if heading:
                if current is not None and current.get("lines"):
                    sections.append(current)
                current = {
                    "name": heading,
                    "pages": [page_number],
                    "lines": [],
                }
                continue
            if current is not None:
                current["lines"].append(line)
                if page_number not in current["pages"]:
                    current["pages"].append(page_number)
    if current is not None and current.get("lines"):
        sections.append(current)

    normalized: list[dict[str, Any]] = []
    for section in sections[:16]:
        text = " ".join(section.get("lines") or [])
        if not text:
            continue
        normalized.append({
            "name": section["name"],
            "pages": sorted({int(value) for value in section.get("pages", []) if value}),
            "char_count": len(text),
            "excerpt": _left_truncate(text, _MAX_SECTION_EXCERPT),
        })
    return normalized


def _extract_keywords(metadata: dict[str, Any], page_text: list[dict[str, Any]]) -> list[str]:
    raw = str(metadata.get("keywords") or "").strip()
    if not raw:
        head = "\n".join(str(item.get("text") or "") for item in page_text[:2])
        match = re.search(r"(?:keywords?|关键词)\s*[:：]\s*([^\n]{4,320})", head, re.I)
        if match:
            raw = match.group(1)
    if not raw:
        return []
    parts = re.split(r"[;,；，·|]", raw)
    output: list[str] = []
    for part in parts:
        value = part.strip(" .。")
        if 1 < len(value) <= 80 and value.lower() not in {"keywords", "keyword"}:
            if value not in output:
                output.append(value)
    return output[:12]


def _extract_doi(text: str) -> str | None:
    match = re.search(
        r"\b10\.\d{4,9}/[-._;()/:A-Za-z0-9]+",
        text or "",
    )
    return match.group(0).rstrip(".,;)") if match else None


def _extract_journal(
    metadata: dict[str, Any],
    page_text: list[dict[str, Any]],
) -> tuple[str | None, str | None]:
    """Extract an explicit journal name without guessing from unrelated text."""

    for key in ("subject", "keywords"):
        raw = " ".join(str(metadata.get(key) or "").split())
        if not raw or len(raw) > 120:
            continue
        match = _JOURNAL_INLINE_RE.match(raw)
        if match:
            value = " ".join(match.group(1).split()).strip(" ,;:")
            if 3 <= len(value) <= 100:
                return value, f"pdf_metadata_{key}"

    first_page = next(
        (str(item.get("text") or "") for item in page_text if item.get("text")),
        "",
    )
    for raw_line in first_page.splitlines()[:45]:
        line = " ".join(raw_line.split()).strip(" •·|")
        if not line or len(line) > 140 or len(line.split()) > 15:
            continue
        if re.match(r"(?i)^(?:doi\s*:|https?://|www\.|volume\b|vol\.)", line):
            continue
        match = _JOURNAL_INLINE_RE.match(line)
        if not match:
            continue
        value = " ".join(match.group(1).split()).strip(" ,;:")
        if 3 <= len(value) <= 100:
            return value, "first_page_header_rule"
    return None, None


def _extract_year(metadata: dict[str, Any], text: str) -> int | None:
    creation = str(metadata.get("creationDate") or "")
    match = re.search(r"(?:D:)?((?:19|20)\d{2})", creation)
    if match:
        return int(match.group(1))
    match = re.search(r"(?:©|\(c\)|copyright)\s*((?:19|20)\d{2})", text, re.I)
    return int(match.group(1)) if match else None


def _extract_authors(metadata: dict[str, Any]) -> tuple[str | None, list[str]]:
    raw = str(metadata.get("author") or "").strip()
    if not raw:
        return None, []
    parts = [part.strip() for part in re.split(r";|\band\b", raw, flags=re.I) if part.strip()]
    return raw, parts[:20] or [raw]


def _select_key_points(abstract: str | None, sections: list[dict[str, Any]]) -> list[str]:
    corpus = abstract or ""
    if not corpus:
        conclusion = next(
            (item for item in sections if item.get("name") == "Conclusion"),
            None,
        )
        corpus = str(conclusion.get("excerpt") or "") if conclusion else ""
    if not corpus:
        return []
    sentences = [
        _left_truncate(sentence, 320)
        for sentence in re.split(r"(?<=[.!?。！？])\s+", corpus)
        if 35 <= len(sentence.strip()) <= 520
    ]
    scored = []
    for index, sentence in enumerate(sentences):
        lowered = sentence.lower()
        score = sum(1 for term in _KEY_POINT_TERMS if term in lowered)
        if score or not scored:
            scored.append((score, index, sentence))
    scored.sort(key=lambda item: (-item[0], item[1]))
    selected = sorted(scored[: _MAX_KEY_POINTS], key=lambda item: item[1])
    return [item[2] for item in selected if item[2]]


def _document_context(
    source: Path,
    parsed: dict[str, Any],
    destination: Path,
) -> dict[str, Any]:
    page_text = _page_text_from(parsed, source, destination)
    metadata = _read_pdf_metadata(source)
    full_text = "\n".join(str(item.get("text") or "") for item in page_text)
    sections = _extract_sections(page_text)
    abstract = _extract_abstract(page_text, full_text)
    author, authors = _extract_authors(metadata)
    journal, journal_source = _extract_journal(metadata, page_text)
    page_count = int(parsed.get("pages") or len(page_text) or 0)
    total_chars = sum(len(str(item.get("text") or "")) for item in page_text)
    avg_chars = round(total_chars / max(1, page_count), 2)
    title = _resolve_document_title(source, metadata, page_text)
    first_page_text = next(
        (str(item.get("text") or "") for item in page_text if item.get("text")),
        "",
    )
    return {
        "page_text": page_text,
        "metadata": {
            "title": title,
            "author": author,
            "authors": authors,
            "journal": journal,
            "journal_source": journal_source,
            "year": _extract_year(metadata, full_text),
            "doi": _extract_doi(full_text),
            "keywords": _extract_keywords(metadata, page_text),
            "pages": page_count,
        },
        "summary": {
            "abstract": abstract,
            "key_points": _select_key_points(abstract, sections),
            "section_outline": [
                {"name": item.get("name"), "pages": item.get("pages")}
                for item in sections
            ],
            "text_excerpt": _left_truncate(first_page_text, 1200),
            "generated_by": "extractive_rules_v1",
        },
        "document": {
            "page_count": page_count,
            "avg_chars_per_page": avg_chars,
            "has_text": bool(full_text.strip()),
            "ocr_recommended": avg_chars < 80,
            "text_manifest": _relative(parsed.get("manifest_file"), destination),
            "sections": sections,
        },
    }


def _manifest_figures(
    parsed: dict[str, Any],
    located: dict[str, Any] | None,
    destination: Path,
) -> list[dict[str, Any]]:
    candidates: list[Any] = []
    if located and isinstance(located.get("figures"), list):
        candidates = located["figures"]
    if not candidates:
        manifest = _load_json(parsed.get("manifest_file"))
        if isinstance(manifest.get("figures"), list):
            candidates = manifest["figures"]
    if not candidates:
        manifest = _load_json(destination / "document.json")
        if isinstance(manifest.get("figures"), list):
            candidates = manifest["figures"]

    catalog: list[dict[str, Any]] = []
    for index, figure in enumerate(candidates[:_MAX_CATALOG_FIGURES], 1):
        if not isinstance(figure, dict):
            continue
        label = str(figure.get("label") or figure.get("figure_label") or index)
        page = figure.get("page")
        panels = figure.get("panels") if isinstance(figure.get("panels"), list) else []
        line_panels = figure.get("line_panels")
        if not isinstance(line_panels, list):
            line_panels = [
                panel for panel in panels
                if isinstance(panel, dict)
                and str((panel.get("classification") or {}).get("chart_type") or "").lower()
                in {"line_chart", "chart", "curve"}
            ]
        families = figure.get("chart_families")
        if not isinstance(families, list):
            families = [figure.get("chart_family")] if figure.get("chart_family") else []
        catalog.append({
            "figure_id": figure.get("figure_id") or f"p{page}_f{label}",
            "label": label,
            "page": page,
            "caption": _left_truncate(str(figure.get("caption") or ""), 500),
            "chart_family": figure.get("chart_family") or (families[0] if families else "Generic"),
            "chart_families": families,
            "source_kind": figure.get("source_kind"),
            "image": _relative(
                figure.get("path") or figure.get("image") or figure.get("figure_image_file"),
                destination,
            ),
            "panels_total": int(figure.get("panels_extracted") or len(panels) or 0),
            "line_panels": len(line_panels),
            "is_chart": bool(line_panels) or bool(families),
            "analyzed": False,
            "analysis_status": "cataloged",
            **_copy_geometry(figure, _FIGURE_GEOMETRY_KEYS),
        })
    return catalog


def _compact_panel(panel: dict[str, Any], destination: Path) -> dict[str, Any]:
    panel_data = panel.get("panel") if isinstance(panel.get("panel"), dict) else {}
    calibration = panel.get("calibration") if isinstance(panel.get("calibration"), dict) else {}
    curves = panel.get("curves") if isinstance(panel.get("curves"), list) else []
    spaces = sorted({
        str(
            curve.get("coordinate_space")
            or panel.get("coordinate_space")
            or calibration.get("coordinate_space")
            or "unknown"
        )
        for curve in curves
        if isinstance(curve, dict)
    })
    warnings = panel.get("warnings")
    if not isinstance(warnings, list):
        warnings = []
    return {
        "panel_id": panel_data.get("panel_id") or panel.get("panel_id"),
        "figure_id": panel_data.get("figure_id") or panel.get("figure_id"),
        "image": _relative(
            panel_data.get("path")
            or panel.get("panel_image_file")
            or panel.get("image_file"),
            destination,
        ),
        "chart_family": panel.get("chart_family"),
        "n_curves": panel.get("n_curves"),
        "coordinate_spaces": spaces,
        "axis_calibrated": bool(calibration.get("calibrated")),
        "calibration_confidence": calibration.get("calibration_confidence"),
        "status": panel.get("status"),
        "overlay": _relative(panel.get("overlay_file"), destination),
        "result": _relative(panel.get("result_file"), destination),
        "csv": _relative(panel.get("csv_file"), destination),
        "xlsx": _relative(panel.get("excel_file"), destination),
        "warnings": warnings[:8],
        "review_required": bool(panel.get("review_required")),
        **_copy_geometry(panel_data or panel, _PANEL_GEOMETRY_KEYS),
    }


def _normalize_analyzed_figure(
    figure: dict[str, Any],
    destination: Path,
) -> dict[str, Any]:
    label = str(figure.get("figure_label") or figure.get("label") or "")
    page = figure.get("page")
    raw_panels = figure.get("panels") if isinstance(figure.get("panels"), list) else []
    panels = []
    for panel in raw_panels:
        if not isinstance(panel, dict):
            continue
        if "panel" in panel or "calibration" in panel or "curves" in panel:
            panels.append(_compact_panel(panel, destination))
            continue
        # Compact panel summaries produced by process_pdf_document_figures.
        spaces = panel.get("coordinate_spaces")
        if not isinstance(spaces, list):
            spaces = [panel.get("coordinate_space")] if panel.get("coordinate_space") else []
        panels.append({
            "panel_id": panel.get("panel_id"),
            "figure_id": panel.get("figure_id"),
            "image": _relative(
                panel.get("panel_image_file") or panel.get("image_file"),
                destination,
            ),
            "chart_family": panel.get("chart_family"),
            "n_curves": panel.get("n_curves"),
            "coordinate_spaces": spaces,
            "axis_calibrated": bool(panel.get("axis_calibrated")),
            "calibration_confidence": panel.get("calibration_confidence"),
            "status": panel.get("status"),
            "overlay": _relative(panel.get("overlay_file"), destination),
            "result": _relative(panel.get("result_file"), destination),
            "csv": _relative(panel.get("csv_file"), destination),
            "xlsx": _relative(panel.get("excel_file"), destination),
            "warnings": panel.get("warnings") or [],
            "review_required": bool(panel.get("review_required")),
            **_copy_geometry(panel, _PANEL_GEOMETRY_KEYS),
        })
    curves = sum(int(item.get("n_curves") or 0) for item in panels)
    spaces = sorted({
        str(space)
        for panel in panels
        for space in (panel.get("coordinate_spaces") or [])
        if space
    })
    confidences = [
        float(panel["calibration_confidence"])
        for panel in panels
        if panel.get("calibration_confidence") is not None
    ]
    status = str(figure.get("status") or "ok").lower()
    if status == "degraded":
        status = "partial"
    warnings = figure.get("degradation_reasons") or []
    return {
        "figure_id": f"p{page}_f{label}",
        "label": label,
        "page": page,
        "caption": _left_truncate(str(figure.get("caption") or ""), 500),
        "chart_family": figure.get("chart_family") or "Generic",
        "chart_families": figure.get("chart_families") or [figure.get("chart_family") or "Generic"],
        "status": status,
        "panels_extracted": int(figure.get("panels_extracted") or len(panels)),
        "n_curves": curves,
        "coordinate_spaces": spaces,
        "axis_calibrated": bool(panels) and all(item.get("axis_calibrated") for item in panels),
        "calibration_confidence": (
            round(min(confidences), 4) if confidences else None
        ),
        "image": _relative(
            figure.get("figure_image_file") or figure.get("path"),
            destination,
        ),
        "panels": panels,
        "warnings": warnings[:12] if isinstance(warnings, list) else [],
        "review_required": bool(
            figure.get("review_required")
            or any(item.get("review_required") for item in panels)
            or status not in {"ok"}
        ),
        **_copy_geometry(figure, _FIGURE_GEOMETRY_KEYS),
    }


def _normalize_single_workflow(
    workflow: dict[str, Any],
    destination: Path,
) -> list[dict[str, Any]]:
    selected = workflow.get("selected_figure") if isinstance(workflow.get("selected_figure"), dict) else {}
    extraction = workflow.get("extraction") if isinstance(workflow.get("extraction"), dict) else {}
    if not selected:
        return []
    raw_panels = extraction.get("panels") if isinstance(extraction.get("panels"), list) else []
    merged = {
        **selected,
        "figure_label": selected.get("label"),
        "figure_image_file": selected.get("image_file") or selected.get("path"),
        "status": extraction.get("status") or workflow.get("status") or "ok",
        "panels_extracted": extraction.get("panels_extracted") or len(raw_panels),
        "panels": raw_panels,
        "review_required": workflow.get("review_required"),
        "degradation_reasons": workflow.get("degradation_reasons") or [],
    }
    return [_normalize_analyzed_figure(merged, destination)]


def _merge_catalog_with_analysis(
    catalog: list[dict[str, Any]],
    analyzed: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    analyzed_by_key = {
        (str(item.get("label")), item.get("page")): item
        for item in analyzed
    }
    merged_catalog: list[dict[str, Any]] = []
    consumed_analysis: set[int] = set()
    for entry in catalog:
        key = (str(entry.get("label")), entry.get("page"))
        analysis = analyzed_by_key.get(key) or analyzed_by_key.get((str(entry.get("label")), None))
        item = dict(entry)
        if analysis:
            consumed_analysis.add(id(analysis))
            item.update({
                "analyzed": True,
                "analysis_status": analysis.get("status"),
                "n_curves": analysis.get("n_curves"),
                "coordinate_spaces": analysis.get("coordinate_spaces"),
                "panels_extracted": analysis.get("panels_extracted"),
            })
        merged_catalog.append(item)
    for analysis in analyzed:
        if id(analysis) in consumed_analysis:
            continue
        merged_catalog.append({
            "figure_id": analysis.get("figure_id"),
            "label": analysis.get("label"),
            "page": analysis.get("page"),
            "caption": analysis.get("caption"),
            "chart_family": analysis.get("chart_family"),
            "chart_families": analysis.get("chart_families"),
            "image": analysis.get("image"),
            "panels_total": analysis.get("panels_extracted"),
            "line_panels": analysis.get("panels_extracted"),
            "is_chart": True,
            "analyzed": True,
            "analysis_status": analysis.get("status"),
            "n_curves": analysis.get("n_curves"),
            "coordinate_spaces": analysis.get("coordinate_spaces"),
        })
    return merged_catalog, analyzed


def _compact_recipe(recipe_tool_result: dict[str, Any], destination: Path) -> dict[str, Any]:
    envelope = recipe_tool_result if isinstance(recipe_tool_result, dict) else {}
    draft = envelope.get("result") if isinstance(envelope.get("result"), dict) else envelope
    sample = draft.get("sample") if isinstance(draft.get("sample"), dict) else {}
    recipe = draft.get("recipe") if isinstance(draft.get("recipe"), dict) else {}
    process = draft.get("process") if isinstance(draft.get("process"), dict) else {}
    precursors = recipe.get("precursors") if isinstance(recipe.get("precursors"), list) else []
    steps = process.get("steps") if isinstance(process.get("steps"), list) else []
    warnings = draft.get("warnings") if isinstance(draft.get("warnings"), list) else []
    confidence = draft.get("confidence") if isinstance(draft.get("confidence"), dict) else {}
    return {
        "status": draft.get("status") or envelope.get("status") or "draft",
        "target_formula": sample.get("formula"),
        "formula_candidates": (sample.get("formula_candidates") or [])[:6],
        "precursors": [
            {
                "name": item.get("name") or item.get("formula"),
                "formula": item.get("formula"),
                "amount": item.get("amount"),
                "unit": item.get("unit"),
            }
            for item in precursors[:12]
            if isinstance(item, dict)
        ],
        "solvents": recipe.get("solvents") or [],
        "steps": [
            {
                "step": item.get("step"),
                "operation": item.get("operation"),
                "temperature_c": item.get("temperature_c"),
                "time_h": item.get("time_h"),
                "atmosphere": item.get("atmosphere"),
            }
            for item in steps[:20]
            if isinstance(item, dict)
        ],
        "confidence": confidence.get("overall"),
        "warnings": warnings[:10],
        "review_required": True,
        "draft": _relative(destination / "recipe_draft.json", destination)
        if (destination / "recipe_draft.json").is_file() else None,
    }


def _coordinate_reliability(coordinate_spaces: list[str]) -> tuple[list[str], list[str]]:
    usable: list[str] = []
    not_usable: list[str] = []
    spaces = set(coordinate_spaces or [])
    if "real" in spaces:
        usable.extend(["curve_shape", "relative_trend", "physical_x_and_y_quantification"])
    elif "x_real_y_pixel" in spaces:
        usable.extend(["curve_shape", "relative_trend", "physical_x_peak_positions"])
        not_usable.append("absolute_y_or_capacity_quantification")
    elif spaces:
        usable.append("curve_shape")
        not_usable.extend(["physical_x_peak_positions", "absolute_y_quantification"])
    return list(dict.fromkeys(usable)), list(dict.fromkeys(not_usable))


def _write_markdown(path: Path, paper: dict[str, Any]) -> None:
    metadata = paper.get("metadata") or {}
    summary = paper.get("summary") or {}
    lines = [f"# {metadata.get('title') or paper.get('paper_id')}", ""]
    if metadata.get("authors"):
        lines.append(f"- 作者：{', '.join(metadata['authors'])}")
    if metadata.get("year"):
        lines.append(f"- 年份：{metadata['year']}")
    if metadata.get("doi"):
        lines.append(f"- DOI：{metadata['doi']}")
    lines.extend([
        f"- 页数：{metadata.get('pages')}",
        f"- 状态：{paper.get('status')}",
        "",
    ])

    # ##20261220 qing.zhou [PROJECT-ONLY] [BILINGUAL-BRIEF]
    # Keep the original English abstract for auditability and place a compact
    # Chinese digest, structured facts and bilingual conclusions above it.
    brief = paper.get("paper_brief") if isinstance(paper.get("paper_brief"), dict) else {}
    if brief:
        title_pair = brief.get("title") or {}
        title_en = str(title_pair.get("en") or metadata.get("title") or "未命名论文")
        title_zh = str(title_pair.get("zh") or "")
        abstract_pair = brief.get("abstract") or {}
        lines.extend([
            "## 中文速览 / Bilingual Brief",
            "",
            f"- 标题（EN）：{title_en}",
            f"- 标题（中文）：{title_zh or '待本地 Qwen 补全或人工翻译'}",
            f"- 摘要（中文）：{abstract_pair.get('zh') or '未识别到摘要。'}",
            f"- 摘要（English）：{abstract_pair.get('en') or summary.get('abstract') or 'No abstract detected.'}",
            "",
        ])
        conclusions = brief.get("key_conclusions") or []
        if conclusions:
            lines.extend(["### 关键结论 / Key conclusions", ""])
            for index, item in enumerate(conclusions[:4], 1):
                lines.append(f"#### 结论 {index}")
                lines.append("")
                if item.get("zh"):
                    lines.append(f"- 中文：{item['zh']}")
                else:
                    lines.append("- 中文：中文译述未生成，以下保留英文依据。")
                lines.append(f"- English：{item.get('en') or '—'}")
                lines.append("")

        materials = brief.get("materials") or {}
        formulas = materials.get("formulas") or []
        elements = materials.get("elements") or []
        material_types = materials.get("types") or []
        if formulas or elements or material_types:
            lines.extend(["### 材料与元素 / Materials and elements", ""])
            if formulas:
                lines.append(
                    "- 化学式："
                    + "、".join(str(item) for item in formulas[:12])
                )
            if elements:
                lines.append(
                    "- 元素："
                    + "、".join(
                        f"{item.get('symbol')}（{item.get('name_zh') or item.get('name_en')}）"
                        for item in elements[:16]
                        if isinstance(item, dict)
                    )
                )
            if material_types:
                lines.append(
                    "- 材料类型："
                    + "、".join(
                        f"{item.get('name_zh')} / {item.get('name_en')}"
                        for item in material_types[:10]
                        if isinstance(item, dict)
                    )
                )
            lines.append("")

        conditions = brief.get("experimental_conditions") or []
        if conditions:
            lines.extend([
                "### 实验条件与量化信息 / Conditions",
                "",
                "| 类别 | 数值 | 页码 | 原文依据 |",
                "| --- | --- | ---: | --- |",
            ])
            for item in conditions[:14]:
                if not isinstance(item, dict):
                    continue
                value = f"{item.get('value') or ''} {item.get('unit') or ''}".strip()
                evidence = str(item.get("evidence") or "").replace("|", "/")
                lines.append(
                    f"| {item.get('label_zh') or item.get('category')} | {value} | "
                    f"{item.get('page') or '—'} | {evidence} |"
                )
            lines.append("")

        techniques = brief.get("techniques") or []
        if techniques:
            lines.extend([
                "### 方法与表征 / Techniques",
                "",
                "- " + "、".join(
                    f"{item.get('name')}（{item.get('name_zh')}）"
                    for item in techniques[:12]
                    if isinstance(item, dict)
                ),
                "",
            ])

    lines.extend([
        "## 摘要（English / 原文）",
        "",
        summary.get("abstract") or "未自动识别到摘要。",
        "",
    ])
    key_points = summary.get("key_points") or []
    if key_points:
        lines.extend(["## 要点（English / 原文）", ""])
        lines.extend(f"- {item}" for item in key_points)
        lines.append("")
    analyzed_figures = paper.get("figures") or []
    figures = analyzed_figures or paper.get("figure_catalog") or []
    lines.extend(["## 图表", ""])
    if figures:
        lines.append("| Figure | 页 | 图型 | 曲线 | 坐标 | 状态 |")
        lines.append("| --- | ---: | --- | ---: | --- | --- |")
        for figure in figures:
            spaces = ", ".join(figure.get("coordinate_spaces") or []) or "—"
            if figure in analyzed_figures:
                curves = figure.get("n_curves", 0)
                status = figure.get("status") or "ok"
            else:
                curves = figure.get("n_curves")
                status = (
                    figure.get("analysis_status")
                    or ("cataloged" if figure.get("is_chart") else "non_chart")
                )
            lines.append(
                f"| {figure.get('label')} | {figure.get('page')} | "
                f"{figure.get('chart_family') or 'Generic'} | "
                f"{'—' if curves is None else curves} | {spaces} | "
                f"{status} |"
            )
    else:
        lines.append("未定位到带图注的 Figure。")
    lines.append("")
    recipe = paper.get("recipe")
    if recipe:
        lines.extend([
            "## 配方草稿",
            "",
            f"- 目标化学式：{recipe.get('target_formula') or '未确认'}",
            f"- 前驱体数量：{len(recipe.get('precursors') or [])}",
            f"- 工艺步骤数量：{len(recipe.get('steps') or [])}",
            f"- 审核要求：{'需要人工审核' if recipe.get('review_required') else '无需'}",
            "",
        ])
    structured = (
        paper.get("experimental_records")
        if isinstance(paper.get("experimental_records"), dict)
        else {}
    )
    if structured and structured.get("status") != "error":
        counts = (structured.get("coverage") or {}).get("record_counts") or {}
        traceability = structured.get("coverage") or {}
        lines.extend([
            "## 结构化实验数据",
            "",
            (
                f"- 记录数量：材料 {counts.get('materials', 0)}，"
                f"样品 {counts.get('samples', 0)}，"
                f"实验条件 {counts.get('conditions', 0)}，"
                f"Figure {counts.get('figures', 0)}，"
                f"Panel {counts.get('panels', 0)}，"
                f"曲线 {counts.get('curves', 0)}"
            ),
            (
                "- 来源可追溯记录："
                f"{traceability.get('traceable_record_count', 0)} / "
                f"{traceability.get('total_record_count', 0)}"
            ),
            "- 结构化结果不含推测补齐字段；缺失条件保留在 missing_fields 中。",
            "",
        ])
        for sample in (structured.get("samples") or [])[:4]:
            if not isinstance(sample, dict):
                continue
            missing = sample.get("missing_fields") or []
            lines.append(
                f"- 样品 {sample.get('sample_id')}（{sample.get('formula') or '未解析化学式'}）"
                f"缺失字段：{', '.join(missing) if missing else '无'}"
            )
        if structured.get("samples"):
            lines.append("")
    reliability = paper.get("reliability") or {}
    lines.extend([
        "## 可靠性",
        "",
        f"- 状态：{reliability.get('status')}",
        f"- 适用：{', '.join(reliability.get('usable_for') or []) or '—'}",
        f"- 不适用：{', '.join(reliability.get('not_usable_for') or []) or '—'}",
        "",
    ])
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def refresh_paper_outputs(
    paper: dict[str, Any],
    paper_json_file: str | Path,
    paper_markdown_file: str | Path | None = None,
) -> None:
    """Rewrite paper artifacts after an optional bilingual translation pass."""

    json_path = Path(paper_json_file)
    markdown_path = (
        Path(paper_markdown_file)
        if paper_markdown_file
        else json_path.with_name("paper.md")
    )
    _write_json(json_path, paper)
    _write_markdown(markdown_path, paper)
    bundle_file = json_path.with_name("paper_bundle.zip")
    if bundle_file.is_file():
        _bundle_outputs(json_path.parent, bundle_file)


def _bundle_outputs(destination: Path, bundle_file: Path) -> None:
    """Package only paper outputs, leaving nested workflow zips out."""
    include_roots = (
        "figures",
        "panels",
        "curves",
        "overlays",
        "images",
        "recipes",
    )
    include_files = {
        "paper.json",
        "paper.md",
        "figure_catalog.json",
        "experimental_records.json",
        "review_queue.json",
        "document.json",
        "document.md",
        "document_docling.json",
        "document_docling.md",
        "document_figure_workflow.json",
        "workflow_summary.json",
        "recipe_draft.json",
    }
    candidates: list[Path] = []
    for name in include_files:
        path = destination / name
        if path.is_file():
            candidates.append(path)
    for root_name in include_roots:
        root = destination / root_name
        if root.is_dir():
            candidates.extend(
                path for path in root.rglob("*")
                if path.is_file() and path.suffix.lower() != ".tmp"
            )
    seen = {bundle_file.resolve()}
    total = 0
    bundle_file.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(bundle_file, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(candidates):
            resolved = path.resolve()
            if resolved in seen or not resolved.is_file():
                continue
            size = resolved.stat().st_size
            if total + size > 300 * 1024 * 1024:
                continue
            seen.add(resolved)
            total += size
            try:
                arcname = resolved.relative_to(destination.resolve())
            except ValueError:
                arcname = Path(path.name)
            archive.write(resolved, arcname=str(arcname))


def _error(
    code: str,
    detail: str,
    *,
    pdf_path: str = "",
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    result = {
        "schema_version": PAPER_SCHEMA_VERSION,
        "status": "error",
        "error": code,
        "detail": detail,
        "source": {"path": pdf_path},
        **(extra or {}),
    }
    return {
        "status": "error",
        "error": code,
        "detail": detail,
        "result": result,
        "source": "local_engine:paper_processor",
        "caveat": detail,
        "review_required": True,
    }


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
    """Run the unified paper workflow.

    Supported modes:
    - ``summary``: parse text, extract abstract/key points and catalogue figures
    - ``figures``: catalogue figures and extract curves from captioned line charts
    - ``figure``: extract only the requested Figure/page
    - ``recipe``: extract an ELM-ready recipe draft
    - ``full`` / ``auto``: summary + figures/curves + recipe draft
    """

    from mcp_servers import document_tool as doc

    source = Path(str(pdf_path or "")).expanduser()
    if not source.is_file():
        return _error(
            "pdf_not_found",
            f"PDF 文件不存在：{source}",
            pdf_path=str(source),
        )

    requested_mode = str(mode or "auto").strip().lower()
    if requested_mode not in VALID_MODES:
        return _error(
            "invalid_mode",
            f"不支持的论文模式：{mode}",
            pdf_path=str(source),
            extra={"supported_modes": sorted(VALID_MODES)},
        )
    if requested_mode == "auto":
        resolved_mode = "figure" if (figure_label or page) else "full"
    elif requested_mode == "figure" and not (figure_label or page):
        resolved_mode = "figures"
    else:
        resolved_mode = requested_mode

    try:
        max_figures = max(1, min(50, int(max_figures)))
        max_workers = max(1, min(4, int(max_workers)))
        panel_workers = max(1, min(4, int(panel_workers)))
        page_number = int(page) if page not in (None, "") else None
    except (TypeError, ValueError):
        return _error("invalid_argument", "page/max_figures/workers 参数必须是整数", pdf_path=str(source))

    if extract_recipe is None:
        extract_recipe = resolved_mode in {"auto", "full", "recipe"}

    source_digest = _sha256_file(source)
    paper_id = source_digest[:16]
    destination = (
        Path(output_dir).expanduser().resolve()
        if output_dir
        else ROOT / "data" / "papers" / paper_id
    )
    destination.mkdir(parents=True, exist_ok=True)
    progress = Path(progress_file) if progress_file else destination / "progress.json"

    _write_progress(
        str(progress),
        stage="paper_parse",
        progress=0.05,
        detail="开始解析 PDF 正文与页面结构",
    )

    parsed: dict[str, Any] = {}
    located: dict[str, Any] | None = None
    workflow: dict[str, Any] | None = None
    analyzed_figures: list[dict[str, Any]] = []
    review_items: list[dict[str, Any]] = []
    figure_stage_status = "not_run"
    curve_stage_status = "not_run"
    parser_backend = pdf_backend
    failure_stage = "pdf_parse"

    try:
        if resolved_mode in {"figures", "full"}:
            failure_stage = "figure_workflow"
            figure_progress = destination / "figure_workflow_progress.json"
            figure_progress.unlink(missing_ok=True)
            bridge_stopped, bridge_thread, bridge_consume = (
                _bridge_workflow_progress(figure_progress, str(progress))
            )
            try:
                workflow = doc.process_pdf_document_figures(
                    str(source),
                    pdf_backend=pdf_backend,
                    max_figures=max_figures,
                    output_dir=str(destination),
                    progress_file=str(figure_progress),
                    max_workers=max_workers,
                    panel_workers=panel_workers,
                    requested_family=requested_family,
                )
            finally:
                bridge_stopped.set()
                bridge_thread.join(timeout=1.0)
                bridge_consume()
            parsed = _load_json(workflow.get("manifest_file")) or {
                "status": "ok",
                "pages": (workflow.get("document_summary") or {}).get("pages"),
                "manifest_file": workflow.get("manifest_file"),
            }
            parser_backend = str(workflow.get("pdf_backend") or pdf_backend)
            located = {"figures": (parsed.get("figures") or [])}
            analyzed_figures = [
                _normalize_analyzed_figure(item, destination)
                for item in workflow.get("figures") or []
                if isinstance(item, dict)
            ]
            if workflow.get("status") in {"needs_selection"}:
                figure_stage_status = "not_found"
                review_items.append({
                    "stage": "figure_locate",
                    "reason": workflow.get("selection_status") or "no_matching_figure",
                    "detail": workflow.get("message") or "未找到符合条件的曲线 Figure",
                })
            else:
                figure_stage_status = "ok" if analyzed_figures else "not_found"
            if analyzed_figures:
                degraded_panels = [
                    panel
                    for figure in analyzed_figures
                    for panel in figure.get("panels") or []
                    if panel.get("status") != "ok" or not panel.get("axis_calibrated")
                ]
                curve_stage_status = "partial" if degraded_panels else "ok"
            else:
                curve_stage_status = "not_found"
        elif resolved_mode == "figure":
            failure_stage = "single_figure_workflow"
            workflow = doc.process_pdf_chart_workflow(
                str(source),
                query=f"Figure {figure_label}" if figure_label else "curve",
                figure_label=figure_label,
                page=page_number,
                output_dir=str(destination),
                pdf_backend=pdf_backend,
                requested_family=requested_family,
                material_task=material_task,
                series_index=-1 if material_task else 0,
            )
            parsed = _load_json(workflow.get("manifest_file")) or {
                "status": "ok",
                "pages": (workflow.get("document_summary") or {}).get("pages"),
                "manifest_file": workflow.get("manifest_file"),
            }
            parser_backend = str(workflow.get("pdf_backend") or pdf_backend)
            located = {"figures": (parsed.get("figures") or [])}
            analyzed_figures = _normalize_single_workflow(workflow, destination)
            if analyzed_figures:
                figure_stage_status = "ok"
                degraded = any(
                    item.get("status") not in {"ok"}
                    or not item.get("axis_calibrated")
                    for item in analyzed_figures
                )
                curve_stage_status = "partial" if degraded else "ok"
            else:
                figure_stage_status = "not_found"
                curve_stage_status = "not_found"
                review_items.append({
                    "stage": "figure_locate",
                    "reason": workflow.get("selection_status") or workflow.get("status") or "no_matching_figure",
                    "detail": workflow.get("message") or "未找到指定 Figure",
                })
        else:
            failure_stage = "pdf_parse"
            if pdf_backend == "docling_native":
                parsed = doc.extract_pdf_document_docling(
                    str(source), output_dir=str(destination)
                )
                if parsed.get("status") != "ok":
                    parsed = doc.extract_pdf_document(
                        str(source), output_dir=str(destination)
                    )
                    parsed["backend_fallback"] = {
                        "from": "docling_native",
                        "to": "pymupdf",
                    }
            else:
                parsed = doc.extract_pdf_document(
                    str(source), output_dir=str(destination)
                )
            parser_backend = str(parsed.get("backend") or pdf_backend)
            if parsed.get("status") == "ok" and resolved_mode in {"summary", "auto"}:
                failure_stage = "figure_locate"
                located = doc.find_pdf_figures(
                    str(source), output_dir=str(destination), page=page_number
                )
                figure_stage_status = "ok"
            else:
                located = None
                figure_stage_status = "not_run"
    except Exception as exc:
        # ##20261220 qing.zhou [PROJECT-ONLY] [OBSERVABILITY]
        # Preserve the internal stage and exception class instead of returning a
        # generic "parse_or_analyze" message.  The user gets an actionable
        # boundary while the full traceback stays in worker logs.
        return _error(
            "paper_workflow_failed",
            f"{failure_stage} 阶段失败：{type(exc).__name__}: {exc}",
            pdf_path=str(source),
            extra={
                "stage": failure_stage,
                "error_class": type(exc).__name__,
                "retryable": False,
            },
        )

    if parsed.get("status") not in {None, "ok"}:
        return _error(
            "pdf_parse_failed",
            str(parsed.get("error") or parsed.get("detail") or "PDF 解析失败"),
            pdf_path=str(source),
            extra={"stage": "pdf_parse"},
        )

    _write_progress(
        str(progress),
        stage="document_catalog",
        progress=0.88 if workflow is not None else 0.25,
        detail=(
            "正在整理论文摘要、章节与图表目录"
            if workflow is not None
            else "正在提取摘要、章节与图表目录"
        ),
    )
    context = _document_context(source, parsed, destination)
    metadata = context["metadata"]
    summary = context["summary"]
    document = context["document"]
    summary_available = bool(
        summary.get("abstract")
        or summary.get("key_points")
        or summary.get("text_excerpt")
    )
    if document.get("ocr_recommended"):
        review_items.append({
            "stage": "pdf_parse",
            "reason": "low_text_density",
            "detail": "PDF 文本较少，可能是扫描件；当前未自动进入 OCR 重解析",
        })

    # Build the full figure catalog from the parsed manifest where available.
    catalog = _manifest_figures(parsed, located, destination)
    catalog, analyzed_figures = _merge_catalog_with_analysis(catalog, analyzed_figures)
    if figure_stage_status == "ok":
        line_charts = sum(1 for item in catalog if item.get("line_panels"))
        if line_charts == 0 and resolved_mode in {"summary", "full"}:
            figure_stage_status = "not_found"
        elif line_charts > 0:
            figure_stage_status = "ok"

    recipe: dict[str, Any] | None = None
    recipe_stage: dict[str, Any] = {"status": "not_run", "review_required": False}
    if extract_recipe:
        _write_progress(
            str(progress),
            stage="recipe_extraction",
            progress=0.91 if workflow is not None else 0.88,
            detail="正在抽取 Methods 配方与工艺草稿",
        )
        try:
            recipe_raw = doc.extract_pdf_recipe(
                str(source),
                output_dir=str(destination),
            )
            recipe = _compact_recipe(recipe_raw, destination)
            recipe_stage = {
                "status": recipe.get("status") or "draft",
                "review_required": True,
                "target_formula": recipe.get("target_formula"),
                "precursors": len(recipe.get("precursors") or []),
                "steps": len(recipe.get("steps") or []),
            }
            if recipe.get("warnings"):
                review_items.append({
                    "stage": "recipe_extraction",
                    "reason": "recipe_draft_needs_review",
                    "detail": "; ".join(recipe["warnings"][:3]),
                })
        except Exception as exc:
            recipe_stage = {
                "status": "error",
                "review_required": True,
                "error": f"{type(exc).__name__}: {exc}",
            }
            review_items.append({
                "stage": "recipe_extraction",
                "reason": "recipe_extraction_failed",
                "detail": recipe_stage["error"],
            })

    # ##20261220 qing.zhou [PROJECT-ONLY] [BILINGUAL-BRIEF]
    # This layer is deterministic and remains useful even when the optional
    # Agent-side Qwen translation is disabled (answer_mode=deterministic).
    paper_brief = build_paper_brief(
        metadata=metadata,
        summary=summary,
        sections=document.get("sections") or [],
        page_text=context.get("page_text") or [],
        figures=analyzed_figures or catalog,
    )
    recipe_full = _load_json(destination / "recipe_draft.json") or (recipe or {})
    try:
        experimental_records = build_paper_experiment_graph(
            paper_id=paper_id,
            source={
                "filename": source.name,
                "sha256": source_digest,
                "size_bytes": source.stat().st_size,
                "backend": parser_backend,
            },
            metadata=metadata,
            summary=summary,
            sections=document.get("sections") or [],
            page_text=context.get("page_text") or [],
            figures=analyzed_figures,
            figure_catalog=catalog,
            paper_brief=paper_brief,
            recipe=recipe_full,
            output_dir=destination,
        )
    except Exception as exc:
        experimental_records = {
            "schema_version": "mat-ai/paper-experimental-data/v1",
            "generated_by": "deterministic_paper_experiment_graph_v1",
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
            "paper": {"paper_id": paper_id},
            "review_required": True,
        }
        review_items.append({
            "stage": "experimental_structuring",
            "reason": "experimental_graph_build_failed",
            "detail": experimental_records["error"],
        })

    _write_progress(
        str(progress),
        stage="assemble_outputs",
        progress=0.94,
        detail="正在汇总可靠性并生成论文包",
    )

    curve_count = sum(int(item.get("n_curves") or 0) for item in analyzed_figures)
    coordinate_spaces = sorted({
        str(space)
        for figure in analyzed_figures
        for space in (figure.get("coordinate_spaces") or [])
        if space
    })
    for figure in analyzed_figures:
        for panel in figure.get("panels") or []:
            if panel.get("review_required") or panel.get("status") not in {None, "ok"}:
                review_items.append({
                    "stage": "curve_extraction",
                    "figure_label": figure.get("label"),
                    "page": figure.get("page"),
                    "panel_id": panel.get("panel_id"),
                    "reason": "panel_requires_review",
                    "detail": ", ".join(panel.get("warnings") or []) or "曲线或坐标轴仍需复核",
                })

    usable_for, not_usable_for = _coordinate_reliability(coordinate_spaces)
    if resolved_mode in {"summary", "full", "auto"}:
        usable_for = list(dict.fromkeys(["literature_summary", *usable_for]))
    if catalog:
        usable_for = list(dict.fromkeys([*usable_for, "figure_catalog"]))
    if document.get("ocr_recommended"):
        not_usable_for = list(dict.fromkeys([*not_usable_for, "full_text_without_ocr"]))

    if resolved_mode in {"figures", "figure"} and not analyzed_figures:
        overall_status = "needs_review"
    elif curve_stage_status == "partial" or (extract_recipe and recipe_stage.get("status") == "error"):
        overall_status = "partial"
    elif document.get("ocr_recommended") and resolved_mode in {"summary", "recipe"}:
        overall_status = "needs_review"
    elif not summary_available and resolved_mode in {"summary", "full", "recipe"}:
        overall_status = "needs_review"
    else:
        overall_status = "ok"

    review_reasons = list(dict.fromkeys(
        str(item.get("reason"))
        for item in review_items
        if item.get("reason")
    ))
    stages = {
        "pdf_parse": {
            "status": "partial" if document.get("ocr_recommended") else "ok",
            "backend": parser_backend,
            "pages": metadata.get("pages"),
            "avg_chars_per_page": document.get("avg_chars_per_page"),
        },
        "document_summary": {
            "status": "ok" if summary_available else "needs_review",
            "method": summary.get("generated_by"),
        },
        "figure_locate": {
            "status": figure_stage_status,
            "figures_total": len(catalog),
            "line_chart_figures": sum(1 for item in catalog if item.get("line_panels")),
        },
        "curve_extraction": {
            "status": curve_stage_status,
            "figures_processed": len(analyzed_figures),
            "curves": curve_count,
            "coordinate_spaces": coordinate_spaces,
            "axis_calibrated": bool(analyzed_figures) and all(
                item.get("axis_calibrated") for item in analyzed_figures
            ),
        },
        "recipe_extraction": recipe_stage,
        "experimental_structuring": {
            "status": experimental_records.get("status"),
            "traceable_records": (
                experimental_records.get("coverage") or {}
            ).get("traceable_record_count"),
            "total_records": (
                experimental_records.get("coverage") or {}
            ).get("total_record_count"),
            "source_traceability_ratio": (
                experimental_records.get("coverage") or {}
            ).get("source_traceability_ratio"),
        },
    }

    paper_json_file = destination / "paper.json"
    paper_markdown_file = destination / "paper.md"
    figure_catalog_file = destination / "figure_catalog.json"
    review_file = destination / "review_queue.json"
    experimental_records_file = destination / "experimental_records.json"
    bundle_file = destination / "paper_bundle.zip"

    paper = {
        "schema_version": PAPER_SCHEMA_VERSION,
        "paper_id": paper_id,
        "status": overall_status,
        "mode": resolved_mode,
        "source": {
            "path": str(source),
            "filename": source.name,
            "sha256": source_digest,
            "size_bytes": source.stat().st_size,
            "backend": parser_backend,
        },
        "metadata": metadata,
        "summary": summary,
        "paper_brief": paper_brief,
        "document": document,
        "figures": analyzed_figures,
        "figure_catalog": catalog,
        "recipe": recipe,
        "experimental_records": experimental_records,
        "reliability": {
            "status": overall_status,
            "stages": stages,
            "usable_for": usable_for,
            "not_usable_for": not_usable_for,
            "review_reasons": review_reasons,
        },
        "review_items": review_items,
        "artifacts": {
            "paper_json": paper_json_file.name,
            "paper_markdown": paper_markdown_file.name,
            "figure_catalog": figure_catalog_file.name,
            "review_queue": review_file.name,
            "experimental_records": experimental_records_file.name,
            "paper_bundle": bundle_file.name,
            # Kept inside the tool result so the Agent/worker can register the
            # package even after the common ToolResultEnvelope is normalized.
            "paper_bundle_file": str(bundle_file),
        },
        "generated_at": _now(),
    }

    _write_json(paper_json_file, paper)
    _write_markdown(paper_markdown_file, paper)
    _write_json(figure_catalog_file, {
        "schema_version": "materials-agent/figure-catalog/v1",
        "paper_id": paper_id,
        "figures": catalog,
    })
    _write_json(experimental_records_file, experimental_records)
    _write_json(review_file, {
        "schema_version": REVIEW_SCHEMA_VERSION,
        "paper_id": paper_id,
        "status": overall_status,
        "review_required": bool(review_items),
        "items": review_items,
    })
    _bundle_outputs(destination, bundle_file)

    _write_progress(
        str(progress),
        stage="completed",
        progress=0.99,
        detail="论文处理完成",
    )
    return {
        "status": overall_status,
        "result": paper,
        "source": "local_engine:paper_processor",
        "caveat": (
            "论文速览由规则抽取并保留英文原文核对；实验条件、元素与含量信息"
            "需结合原论文复核；图表与曲线保留坐标空间和复核边界，"
            "不把仅像素坐标的结果当作真实物理量。"
        ),
        "review_required": bool(review_items) or overall_status != "ok",
        "paper_json_file": str(paper_json_file),
        "paper_markdown_file": str(paper_markdown_file),
        "experimental_records_file": str(experimental_records_file),
        "bundle_file": str(bundle_file),
    }
