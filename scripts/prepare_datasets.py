"""把下载的公开数据集转成 RAG 文献语料（.md）。

输入：data/datasets/*.jsonl
输出：data/literature/*.md（build_index.py 会自动扫描）

用法：python scripts/prepare_datasets.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ROOT / "data/datasets"
LIT = ROOT / "data/literature"
LIT.mkdir(parents=True, exist_ok=True)


def prepare_qa() -> int:
    src = DATASETS / "materialsqa-sft.jsonl"
    if not src.exists():
        return 0
    out = LIT / "materialsqa-corpus.md"
    lines = ["# 材料科学问答知识库（来源：Hancock1111/MaterialsQA-SFT，HF-Mirror）\n"]
    count = 0
    for line in src.read_text(encoding="utf-8").splitlines():
        try:
            d = json.loads(line)
            msgs = d.get("messages", [])
            if len(msgs) >= 2:
                q = msgs[0]["content"].strip()
                a = msgs[1]["content"].strip()
                lines.append(f"## 问：{q}\n\n答：{a}\n")
                count += 1
        except (json.JSONDecodeError, KeyError):
            continue
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"  {out.name}: {count} 条问答")
    return count


def prepare_intel() -> int:
    src = DATASETS / "chinese-materials-train.jsonl"
    if not src.exists():
        return 0
    out = LIT / "china-materials-intel.md"
    lines = ["# 中国材料科技情报（来源：simpleG2023/chinese-materials-science-open-intelligence）\n"]
    count = 0
    for line in src.read_text(encoding="utf-8").splitlines():
        try:
            d = json.loads(line)
            title = d.get("title", "")
            abstract = d.get("abstract", "") or d.get("summary", "")
            if title:
                lines.append(f"## {title}\n\n{abstract}\n\n来源：{d.get('source_url', 'HF-Mirror')}\n")
                count += 1
        except json.JSONDecodeError:
            continue
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"  {out.name}: {count} 条情报")
    return count


def main() -> None:
    print("转换公开数据集为 RAG 语料：")
    n1 = prepare_qa()
    n2 = prepare_intel()
    print(f"完成：共 {n1 + n2} 条，输出到 {LIT}")
    print("下一步：python scripts/build_index.py")


if __name__ == "__main__":
    main()
