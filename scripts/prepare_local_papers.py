"""把本地 PDF 论文直接转换为可供 BM25 索引的 Markdown 语料.

默认读取 ``data/papers/**/*.pdf``，输出到 ``data/literature/papers/*.md``。
这是快速建立单层全文语料的兼容入口；需要保留页码证据和问答结构时，优先使用：
``pdf_to_text.py -> extract_knowledge.py --rule-only -> build_index.py``。

用法：
  python scripts/prepare_local_papers.py
  python scripts/prepare_local_papers.py --input-dir /path/to/pdfs \
      --output-dir data/literature/papers
  python scripts/prepare_local_papers.py --help
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

from pypdf import PdfReader


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_DIR = ROOT / "data" / "papers"
DEFAULT_OUTPUT_DIR = ROOT / "data" / "literature" / "papers"
MAX_CHARS = 18000


def clean(text: str) -> str:
    text = text.replace("\x00", "")
    text = re.sub(r"-\n(?=[a-z])", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def cut_references(text: str) -> str:
    """在 References / Bibliography 处截断，去掉参考文献列表。"""
    match = re.search(
        r"\n\s*(References|Bibliography|REFERENCES|参考文献)\s*\n",
        text,
    )
    if match and match.start() > len(text) * 0.25:
        return text[: match.start()]
    return text


def _output_stem(stem: str) -> str:
    cleaned = re.sub(r"[^\w\u4e00-\u9fff-]+", "_", stem).strip("_")
    return (cleaned or "paper")[:80]


def convert(
    pdf: Path,
    *,
    source_root: Path,
    max_chars: int = MAX_CHARS,
) -> tuple[str, int] | None:
    try:
        reader = PdfReader(str(pdf))
        pages = []
        for page in reader.pages:
            text = clean(page.extract_text() or "")
            if text:
                pages.append(text)
        full = cut_references("\n\n".join(pages))
        if len(full) < 500:
            return None
        truncated = len(full) > max_chars
        body = full[:max_chars]
        try:
            source_label = pdf.relative_to(source_root).as_posix()
        except ValueError:
            source_label = pdf.name
        header = (
            f"# 论文全文摘录：{pdf.stem}\n\n"
            f"> 来源：本地论文 {source_label}（{len(reader.pages)} 页）\n"
            "> 说明：pypdf 文本抽取，已剔除参考文献"
            f"{'，正文按长度截断' if truncated else ''}；公式/图表以文字近似呈现。\n\n"
        )
        return header + body, len(reader.pages)
    except Exception as exc:  # noqa: BLE001
        print(f"  [跳过] {pdf.name}: {exc}")
        return None


def _resolve_path(value: Path) -> Path:
    path = value.expanduser()
    return path if path.is_absolute() else (ROOT / path).resolve()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        action="append",
        type=Path,
        metavar="DIR",
        help=(
            "包含 PDF 的目录，可重复传入；默认使用 data/papers。"
            "相对路径按项目根目录解析。"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Markdown 输出目录；默认 data/literature/papers",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=MAX_CHARS,
        help=f"单篇正文最大字符数；默认 {MAX_CHARS}",
    )
    args = parser.parse_args(argv)
    if args.max_chars < 500:
        parser.error("--max-chars 必须不小于 500")

    input_dirs = [_resolve_path(path) for path in (args.input_dir or [DEFAULT_INPUT_DIR])]
    output_dir = _resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("转换本地论文 PDF 为 RAG 语料：")
    total = 0
    for source_dir in input_dirs:
        if not source_dir.is_dir():
            print(f"  [跳过目录] 不存在：{source_dir}")
            continue
        for pdf in sorted(source_dir.rglob("*.pdf")):
            result = convert(pdf, source_root=source_dir, max_chars=args.max_chars)
            if not result:
                continue
            content, pages = result
            out = output_dir / f"{_output_stem(pdf.stem)}.md"
            out.write_text(content, encoding="utf-8")
            print(f"  {out.name}: {pages} 页 / {len(content)} 字符")
            total += 1
    print(f"完成：{total} 篇 → {output_dir}")
    print("下一步：python scripts/build_index.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
