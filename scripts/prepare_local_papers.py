"""把本机 D:/AI-material 下的论文 PDF 转成 RAG 语料（.md）。

输入：D:/AI-material/AI-papers/*.pdf + D:/AI-material/spaces/papers/*.pdf
输出：data/literature/papers/*.md（build_index.py 递归扫描）

用法：python scripts/prepare_local_papers.py
依赖：pypdf（已安装）
"""
from __future__ import annotations

import re
from pathlib import Path

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
SRC_DIRS = [
    Path("D:/AI-material/AI-papers"),
    Path("D:/AI-material/spaces/papers"),
]
OUT_DIR = ROOT / "data/literature/papers"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 正文抽取上限：单篇最多 18000 字符，避免论文全文把 BM25 索引撑爆
MAX_CHARS = 18000


def clean(text: str) -> str:
    text = text.replace("\x00", "")
    text = re.sub(r"-\n(?=[a-z])", "", text)  # 连字符换行合并
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def cut_references(text: str) -> str:
    """在 References / Bibliography 处截断，去掉参考文献列表。"""
    m = re.search(r"\n\s*(References|Bibliography|REFERENCES)\s*\n", text)
    if m and m.start() > len(text) * 0.25:
        return text[: m.start()]
    return text


def convert(pdf: Path) -> tuple[str, int] | None:
    try:
        reader = PdfReader(str(pdf))
        pages = []
        for p in reader.pages:
            t = clean(p.extract_text() or "")
            if t:
                pages.append(t)
        full = cut_references("\n\n".join(pages))
        if len(full) < 500:
            return None
        truncated = len(full) > MAX_CHARS
        body = full[:MAX_CHARS]
        stem = re.sub(r"[^\w\u4e00-\u9fff-]+", "_", pdf.stem).strip("_")[:60]
        header = (
            f"# 论文全文摘录：{pdf.stem}\n\n"
            f"> 来源：本地论文 {pdf.relative_to(Path('D:/AI-material'))}（{len(reader.pages)} 页）\n"
            f"> 说明：pypdf 文本抽取，已剔除参考文献"
            f"{'，正文按长度截断' if truncated else ''}；公式/图表以文字近似呈现。\n\n"
        )
        return header + body, len(reader.pages)
    except Exception as exc:  # noqa: BLE001
        print(f"  [跳过] {pdf.name}: {exc}")
        return None


def main() -> None:
    print("转换本地论文 PDF 为 RAG 语料：")
    total = 0
    for d in SRC_DIRS:
        if not d.exists():
            continue
        for pdf in sorted(d.rglob("*.pdf")):
            result = convert(pdf)
            if not result:
                continue
            content, pages = result
            out = OUT_DIR / f"{pdf.stem[:80].replace(' ', '_')}.md"
            out.write_text(content, encoding="utf-8")
            print(f"  {out.name}: {pages} 页 / {len(content)} 字符")
            total += 1
    print(f"完成：{total} 篇 → {OUT_DIR}")
    print("下一步：python scripts/build_index.py")


if __name__ == "__main__":
    main()
