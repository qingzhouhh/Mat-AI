"""把本地文献切片，建立 TF-IDF/BM25 稀疏索引，生成 data/index.json。

用法：python scripts/build_index.py
数据源：仅 data/literature/**/*.md（项目自包含语料；D:/AI-material 的 html/md/txt 不入索引）
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent.retriever import build_index as build_sparse_index  # noqa: E402
from agent.literature_metadata import parse_document_metadata  # noqa: E402

CFG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    # 对"## 问：... 答：..."结构的语料，按完整问答条目切分，
    # 避免把一条 Q&A 拦腰截断导致检索命中却拿不到完整答案。
    if "## 问：" in text:
        parts = re.split(r"(?=^## 问：)", text, flags=re.M)
        chunks: list[str] = []
        header = parts[0].strip() if parts and not parts[0].startswith("## 问：") else ""
        for p in parts[1:]:
            p = p.strip()
            if not p:
                continue
            if len(p) <= size * 2:
                chunks.append(p)
            else:
                # 超长条目再按段落切，保留问答标题上下文
                sub, start = [], 0
                while start < len(p):
                    piece = p[start : start + size]
                    if start == 0:
                        piece = p[: size]
                    sub.append(piece)
                    start += size - overlap
                chunks.extend(sub)
        if header:
            chunks.insert(0, header)
        return chunks
    # 普通文本：滑窗切分
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start : start + size])
        start += size - overlap
    return chunks


def main() -> None:
    size = CFG["retrieval"]["chunk_size"]
    overlap = CFG["retrieval"]["chunk_overlap"]

    sources: list[Path] = []
    # 只用项目自包含语料：D:/AI-material 的 html/md/txt 杂项一律不入索引。
    # PDF 论文经 pdf_to_text.py → extract_knowledge.py 转成 knowledge/*.md 后入索引。
    sources.extend(sorted((ROOT / "data/literature").rglob("*.md")))

    print(f"发现 {len(sources)} 个文献文件")
    if not sources:
        print("没有找到文献文件，请检查路径。")
        return

    chunks: list[dict] = []
    cid = 0
    for src in sources:
        text = src.read_text(encoding="utf-8", errors="ignore")
        # ##20261215 qing.zhou [PROJECT-ONLY]
        # Store document-level provenance once per source so every retrieved
        # chunk can explain title/authors/year without re-reading the file.
        metadata = parse_document_metadata(text, str(src))
        for piece in chunk_text(text, size, overlap):
            if len(piece.strip()) < 20:
                continue
            chunk = {
                "chunk_id": cid,
                "source": str(src),
                "text": piece,
            }
            chunk.update(metadata)
            chunks.append(chunk)
            cid += 1
            if cid % 2000 == 0:
                print(f"  已切片 {cid} 个片段...")

    index = build_sparse_index(chunks)
    out = ROOT / CFG["paths"]["index_file"]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(index, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"完成：{len(chunks)} 个片段 → {out}（{(out.stat().st_size / 1e6):.1f} MB）")
    print(f"算法：{index['algorithm']}｜词表大小：{len(index['df'])}")


if __name__ == "__main__":
    main()
