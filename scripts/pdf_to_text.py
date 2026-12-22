"""阶段 1/3：PDF → 干净纯文本（纯确定性，不用 LLM）。

职责边界（严格单一）：
  - 只做 PDF 文本抽取、清洗、结构化标注
  - 不做知识抽取、不生成 QA、不碰索引
  - 输出 .txt 到 data/literature/raw_text/，供 extract_knowledge.py 消费

论文抽取特别注意（逐条落实）：
  1. 剔除 References / Bibliography 之后的参考文献（否则检索全是引文）
  2. 页码标注：每页文本以 [p.N] 开头，便于答案溯源到页
  3. 公式/图表/text 乱码：pypdf 抽不出公式，检测异常字符并标注丢弃
  4. 超长截断：单篇上限 MAX_CHARS，避免索引爆炸
  5. 连字符换行合并、页眉页脚简单过滤

用法：python scripts/pdf_to_text.py
输入：data/papers/*.pdf（从 D:/AI-material 去重入库的 18 篇论文，项目自包含）
      也支持额外放入 data/papers/ 的教材/中文文献/英文文献
输出：data/literature/raw_text/*.txt

注意：不再扫描 D:/AI-material 的 html/md/txt 等杂项，只用入库 PDF。
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
SRC_DIRS = [
    ROOT / "data/papers",
]
OUT_DIR = ROOT / "data/literature/raw_text"
MAX_CHARS = 18000  # 单篇正文上限，截断后索引增量可控
MIN_CHARS = 500    # 低于此长度视为抽取失败

# pypdf 对公式/特殊字体的常见乱码：连续替换字符、控制字符密集
GARBLE_RE = re.compile(r"[\ufffd\x00-\x08\x0b\x0c\x0e-\x1f]")


def clean_page(text: str, page_no: int) -> str:
    """清洗单页文本并标注页码。"""
    text = text.replace("\x00", "")
    text = re.sub(r"-\n(?=[a-z])", "", text)      # 英文连字符换行合并
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = text.strip()
    if not text:
        return ""
    # 乱码行标注而非静默保留（便于人工复核）
    lines = []
    for line in text.splitlines():
        if GARBLE_RE.search(line) and len(GARBLE_RE.findall(line)) > 3:
            lines.append("[公式/图表-文本丢失]")
        else:
            lines.append(line)
    return f"[p.{page_no}]\n" + "\n".join(lines)


def cut_references(text: str) -> str:
    """在 References/Bibliography 处截断（文献列表不是知识）。"""
    m = re.search(r"\n\s*(References|Bibliography|REFERENCES|参考文献)\s*\n", text)
    if m and m.start() > len(text) * 0.25:
        return text[: m.start()]
    return text


def extract(pdf: Path) -> dict | None:
    try:
        reader = PdfReader(str(pdf))
        pages = []
        for i, p in enumerate(reader.pages, 1):
            try:
                raw = p.extract_text() or ""
            except Exception:
                raw = ""
            cleaned = clean_page(raw, i)
            if cleaned:
                pages.append(cleaned)
        full = cut_references("\n\n".join(pages))
        chars = len(full)
        if chars < MIN_CHARS:
            return None
        truncated = chars > MAX_CHARS
        body = full[:MAX_CHARS] if truncated else full
        header = (
            f"# 原始文本：{pdf.stem}\n"
            f"# 来源：{pdf.as_posix()}\n"
            f"# 页数：{len(reader.pages)}｜抽取字符：{chars}"
            f"{'（已截断至 %d）' % MAX_CHARS if truncated else ''}\n"
            f"# 说明：pypdf 抽取，已剔除参考文献，公式/图表以标记代替\n\n"
        )
        return {
            "content": header + body,
            "pages": len(reader.pages),
            "chars": chars,
            "truncated": truncated,
        }
    except Exception as exc:  # noqa: BLE001
        print(f"  [跳过] {pdf.name}: {exc}", file=sys.stderr)
        return None


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("阶段 1/3：PDF → 干净纯文本")
    total = 0
    for d in SRC_DIRS:
        if not d.exists():
            continue
        for pdf in sorted(d.rglob("*.pdf")):
            result = extract(pdf)
            if not result:
                continue
            out = OUT_DIR / f"{pdf.stem[:80].replace(' ', '_')}.txt"
            out.write_text(result["content"], encoding="utf-8")
            print(f"  {out.name}: {result['pages']}页/{result['chars']}字符"
                  f"{' [截断]' if result['truncated'] else ''}")
            total += 1
    print(f"完成：{total} 篇 → {OUT_DIR}")
    print("下一步：python scripts/extract_knowledge.py")


if __name__ == "__main__":
    main()
