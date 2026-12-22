"""Lightweight document metadata for local literature search results.

##20261215 qing.zhou [PROJECT-ONLY]
The original retriever returned only chunk text and a file path.  That made it
hard for the Agent to explain *which* paper an evidence snippet came from and
prevented author-name grounding when the query name appeared in the document's
author block but not in the retrieved chunk.  This module adds optional,
deterministic metadata without introducing any model or network dependency.
"""
from __future__ import annotations

import json
import re
import threading
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


_CACHE: OrderedDict[tuple[str, int, int], dict[str, Any]] = OrderedDict()
_CACHE_LOCK = threading.RLock()
_CACHE_MAX_ITEMS = 256

_JOURNAL_ALIASES = (
    ("JOURNAL OF THE CHINESE CERAMIC SOCIETY", "硅酸盐学报"),
    ("CHINESE JOURNAL OF LUMINESCENCE", "发光学报"),
    ("JOURNAL OF THE AMERICAN CHEMICAL SOCIETY", "JACS"),
    ("ADVANCED MATERIALS", "Advanced Materials"),
    ("CHEMISTRYSELECT", "ChemistrySelect"),
)

_AUTHOR_STOP_PHRASES = frozenset({
    "摘要", "关键词", "关健词", "文章编号", "收稿日期", "基金项目",
    "中图分类号", "文献标志码", "网络出版时间", "通讯作者", "通信作者",
})

_AUTHOR_MARKERS = re.compile(
    r"[\d*∗†‡§¶⁰¹²³⁴⁵⁶⁷⁸⁹]+|"
    r"[（(]\s*(?:[A-Za-z]|\d+|[一二三四五六七八九十]+)\s*[）)]"
)


def _clean_author_segment(value: str) -> str:
    segment = _AUTHOR_MARKERS.sub(" ", value)
    segment = re.sub(r"\s+", " ", segment).strip(" ,，;；、|/")
    return segment


def _chinese_names_from_segment(segment: str) -> list[str]:
    """Parse one comma/semicolon-separated author segment.

    PDF text extraction commonly produces both ``张  乐`` (one name with an
    internal space) and ``张曦月 张乐 孙炳恒 陈浩`` (several names separated by
    spaces).  Treating the whole regex match as one name used to create
    fragments such as ``张曦月张``.  The token rules below preserve internal
    white space while still splitting a row of complete Chinese names.
    """
    cleaned = _clean_author_segment(segment)
    if not cleaned or not re.search(r"[\u4e00-\u9fff]", cleaned):
        return []
    if re.search(r"[A-Za-z]", cleaned):
        return []
    tokens = [token for token in cleaned.split(" ") if token]
    if not tokens:
        return []
    if all(re.fullmatch(r"[\u4e00-\u9fff]", token) for token in tokens):
        name = "".join(tokens)
        return [name] if 2 <= len(name) <= 4 else []
    if all(re.fullmatch(r"[\u4e00-\u9fff]{2,4}", token) for token in tokens):
        return tokens
    if len(tokens) <= 3:
        compact = "".join(tokens)
        if re.fullmatch(r"[\u4e00-\u9fff]{2,4}", compact):
            return [compact]
    names: list[str] = []
    for token in tokens:
        if re.fullmatch(r"[\u4e00-\u9fff]{2,4}", token):
            names.append(token)
    return names


def _latin_names_from_segment(segment: str) -> list[str]:
    cleaned = _clean_author_segment(segment)
    if not cleaned or re.search(r"[\u4e00-\u9fff]", cleaned):
        return []
    # Covers "John Smith", "John A. Smith", "YANG Congcong" and "Smith J.".
    if re.fullmatch(
        r"(?:[A-Z][A-Za-z'’.-]+(?:\s+[A-Z]\.?)?\s+[A-Z][A-Za-z'’.-]+|"
        r"[A-Z]{2,}\s+[A-Z][a-z'’.-]+)",
        cleaned,
    ):
        return [cleaned]
    return []


def _parse_author_line(line: str) -> list[str]:
    pieces = re.split(r"\s*(?:,|，|;|；|、|\||/|\band\b|&)\s*", line)
    names: list[str] = []
    for piece in pieces:
        parsed = _chinese_names_from_segment(piece) or _latin_names_from_segment(piece)
        for name in parsed:
            if 2 <= len(name) <= 4 and name not in _AUTHOR_STOP_PHRASES:
                names.append(name)
    return names


def _clean_title(value: str) -> str:
    title = re.sub(r"^论文知识条目[:：]\s*", "", value.strip())
    title = re.sub(r"_(?:NormalPdf|[\u4e00-\u9fff]{2,4})$", "", title)
    return title.strip()


def _extract_year(text: str, source: str) -> int | None:
    maximum = datetime.now(timezone.utc).year + 1
    search_space = text[:4500]
    for match in re.finditer(r"(?<!\d)((?:19|20)\d{2})(?!\d)", search_space):
        year = int(match.group(1))
        if 1900 <= year <= maximum:
            return year
    filename = Path(source).name
    for match in re.finditer(r"(?<!\d)((?:19|20)\d{2})(?!\d)", filename):
        year = int(match.group(1))
        if 1900 <= year <= maximum:
            return year
    return None


def _extract_journal(text: str) -> str | None:
    head = text[:5000]
    upper = head.upper()
    for marker, display in _JOURNAL_ALIASES:
        if marker in upper:
            return display
    for match in re.finditer(r"([\u4e00-\u9fff\s]{2,24}学报)", head):
        value = re.sub(r"\s+", "", match.group(1))
        if len(value) >= 4:
            return value
    return None


def _clean_bibliographic_text(value: str) -> str:
    text = re.sub(r"\[p\.\d+\]", " ", str(value or ""))
    text = re.sub(r"^>\s*source:.*$", " ", text, flags=re.MULTILINE | re.IGNORECASE)
    text = re.sub(r"^#{1,6}\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"\s+", " ", text)
    return text.strip(" \t\r\n:：;；")


def _extract_abstract(raw: str) -> str | None:
    match = re.search(
        r"(?is)(?:^|\n)\s*(?:#{1,4}\s*)?(?:摘\s*要|Abstract)\s*[:：]?\s*"
        r"(.*?)"
        r"(?=\n\s*(?:#{1,4}\s*)?(?:关\s*键\s*词|关\s*健\s*词|Keywords?\b|"
        r"引\s*言|Introduction\b|1\s*[\.、]\s*引\s*言)|\[p\.\d+\]|\Z)",
        str(raw or ""),
    )
    if not match:
        return None
    text = _clean_bibliographic_text(match.group(1))
    if len(text) < 20:
        return None
    return text[:1600].rstrip()


def _extract_keywords(raw: str) -> list[str]:
    match = re.search(
        r"(?is)(?:^|\n)\s*(?:#{1,4}\s*)?(?:关\s*键\s*词|关\s*健\s*词|Keywords?)\s*[:：]?\s*(.*)",
        str(raw or ""),
    )
    if not match:
        return []
    lines: list[str] = []
    for line in match.group(1).splitlines()[:8]:
        stripped = line.strip()
        if re.match(
            r"^(?:#{1,4}\s*)?(?:引\s*言|Introduction\b|\d+\s*[\.、]|\[p\.\d+\])",
            stripped,
            re.IGNORECASE,
        ):
            break
        if stripped:
            lines.append(stripped)
        if sum(len(item) for item in lines) >= 360:
            break
    segment = _clean_bibliographic_text(" ".join(lines))[:500]
    if not segment:
        return []
    keywords: list[str] = []
    seen: set[str] = set()
    for token in re.split(r"[;；,，、|]+", segment):
        cleaned = re.sub(r"^[\s•·\-–—\d\.、]+", "", token).strip()
        cleaned = cleaned.strip(" \t\r\n:：;；\"'“”‘’")
        if not cleaned or len(cleaned) > 60:
            continue
        if cleaned.lower() in {"关键词", "关键字", "keywords", "keyword"}:
            continue
        key = cleaned.casefold()
        if key in seen:
            continue
        seen.add(key)
        keywords.append(cleaned)
        if len(keywords) >= 12:
            break
    return keywords


def _title_anchor(title: str) -> str:
    anchor = re.split(r"\.\.\.|…|——", title, maxsplit=1)[0]
    anchor = re.sub(r"\s+", "", anchor)
    return anchor[:24]


def _extract_authors(text: str, title: str) -> list[str]:
    """Extract high-confidence Chinese author names from the first-page block."""
    if not title:
        return []
    origin = text.find("[p.1]")
    origin = origin if origin >= 0 else 0
    anchor = _title_anchor(title)
    if not anchor:
        return []
    index = text.find(anchor, origin)
    if index < 0:
        return []
    line_end = text.find("\n", index + len(anchor))
    if line_end < 0:
        return []
    tail = text[line_end + 1 : line_end + 3200]

    lines: list[str] = []
    for raw_line in tail.splitlines()[:60]:
        line = raw_line.strip()
        if not line:
            continue
        if re.match(r"^[（(]", line) and re.search(
            r"(?:大学|学院|研究所|研究院|实验室|公司|中心)",
            line,
        ):
            break
        if re.search(
            r"^(?:摘\s*要|关\s*键\s*词|关\s*健\s*词|Abstract|关键词)",
            line,
            re.IGNORECASE,
        ):
            break
        if line.startswith(("——", "—", ">", "#")):
            continue
        if re.search(
            r"(?:DOI|E-mail|http|文章编号|收稿日期|基金项目|学报|"
            r"Vol\.|No\.|收稿|网络出版)",
            line,
            re.IGNORECASE,
        ):
            continue
        lines.append(line)
        if len(lines) >= 14:
            break
    if not lines:
        return []

    normalized_title = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff]+", "", title)
    authors: list[str] = []
    seen: set[str] = set()
    for line in lines:
        for name in _parse_author_line(line):
            if name in _AUTHOR_STOP_PHRASES or name in normalized_title or name in seen:
                continue
            seen.add(name)
            authors.append(name)
    return authors[:30]


def _looks_like_scholarly_document(text: str, source: str) -> bool:
    """Avoid turning handbook/concept paragraphs into fake author lists.

    The author extractor is intentionally conservative, but generic local
    handbooks have no author block: their first Chinese sentences can resemble
    a row of names.  Only apply name extraction to paper-like documents.
    """
    source_text = str(source or "").replace("\\", "/").lower()
    head = str(text or "")[:7000]
    if (
        source_text.endswith(".pdf")
        or "/paper_batches/" in source_text
        or re.search(r"^>\s*source:\s*.+\.pdf\s*$", head, re.MULTILINE | re.IGNORECASE)
    ):
        return True
    if re.search(
        r"(?:DOI\s*[:：]?|10\.\d{4,9}/|\b(?:JACS|Nature|Science|Advanced Materials|"
        r"ChemistrySelect|Acta Mater\.|Chin\. J\.|Vol\.\s*\d+|学报)\b)",
        head,
        re.IGNORECASE,
    ):
        return True
    return False


def parse_document_metadata(text: str, source: str = "") -> dict[str, Any]:
    """Return optional metadata extracted from a local Markdown document."""
    raw = str(text or "")
    h1 = re.search(r"^#\s+(.+)$", raw, re.MULTILINE)
    title = _clean_title(h1.group(1)) if h1 else ""
    if title and ("..." in title or "…" in title):
        first_page = raw.find("[p.1]")
        if first_page >= 0:
            anchor = _title_anchor(title)
            for candidate in raw[first_page + 5 : first_page + 2500].splitlines():
                compact = re.sub(r"\s+", "", candidate)
                if anchor and anchor in compact and 8 <= len(compact) <= 160:
                    title = compact
                    break
    source_match = re.search(r"^>\s*source:\s*(.+)$", raw, re.MULTILINE)
    document_path = source_match.group(1).strip() if source_match else None
    doi_match = re.search(r"10\.\d{4,9}/[^\s，,；;）)\]]+", raw[:6000])
    scholarly = _looks_like_scholarly_document(raw, source or document_path or "")
    metadata: dict[str, Any] = {
        "title": title or None,
        "authors": _extract_authors(raw, title) if scholarly else [],
        "year": _extract_year(raw, source or document_path or ""),
        "journal": _extract_journal(raw),
        "doi": doi_match.group(0).rstrip("。.") if doi_match else None,
        "abstract": _extract_abstract(raw),
        "keywords": _extract_keywords(raw),
    }
    if document_path:
        metadata["source_document"] = document_path
    return {key: value for key, value in metadata.items() if value not in (None, [], "")}


def metadata_for_source(source: str | Path) -> dict[str, Any]:
    """Read and cache document metadata by path, mtime and size."""
    path = Path(str(source))
    try:
        resolved = path.expanduser().resolve()
        stat = resolved.stat()
    except OSError:
        return {}
    key = (str(resolved), int(stat.st_mtime_ns), int(stat.st_size))
    with _CACHE_LOCK:
        cached = _CACHE.get(key)
        if cached is not None:
            _CACHE.move_to_end(key)
            return dict(cached)
    try:
        text = resolved.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return {}
    metadata = parse_document_metadata(text, str(resolved))
    with _CACHE_LOCK:
        _CACHE[key] = metadata
        _CACHE.move_to_end(key)
        while len(_CACHE) > _CACHE_MAX_ITEMS:
            _CACHE.popitem(last=False)
    return dict(metadata)


def _chunk_section(text: str) -> str | None:
    raw = str(text or "")
    heading = re.search(r"^#{2,4}\s+(.+)$", raw, re.MULTILINE)
    if heading:
        return heading.group(1).strip()[:160]
    first = next((line.strip() for line in raw.splitlines() if line.strip()), "")
    return first[:160] or None


def enrich_result_metadata(
    results: Iterable[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Attach title/author/year/DOI/page metadata to retrieval hits."""
    enriched: list[dict[str, Any]] = []
    for item in results:
        if not isinstance(item, dict):
            continue
        row = dict(item)
        source = str(row.get("source") or "")
        if source:
            for key, value in metadata_for_source(source).items():
                row.setdefault(key, value)
        text = str(row.get("text") or "")
        page = re.search(r"\[p\.(\d+)\]", text)
        if page:
            row.setdefault("page", int(page.group(1)))
        if not row.get("section"):
            section = _chunk_section(text)
            if section:
                row["section"] = section
        enriched.append(row)
    return enriched


def clear_metadata_cache() -> None:
    """Clear the process-local metadata cache (tests/admin)."""
    with _CACHE_LOCK:
        _CACHE.clear()


def metadata_json(metadata: dict[str, Any]) -> str:
    """Compact helper useful for debugging and tests."""
    return json.dumps(metadata, ensure_ascii=False, sort_keys=True)
