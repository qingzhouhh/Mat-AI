"""把 HF `deep-principle/science_materials`（MIT）的 12 个 CSV 转成 RAG 语料。

输入：data/datasets/science-materials/*.csv
输出：data/literature/science-materials-corpus.md

处理逻辑：
- 选择题（Question + Option_A~E + Answer）：展开为"题干 + 选项 + 正确答案"条目；
  答案字母映射回选项全文，避免只留一个字母导致 RAG 检索到也无法作答；
- 结构化回归（smiles → 数值/分类）：转为"已知 X，预测 Y"条目；
- 全部保留 source_ref 字段做溯源。

用法：python scripts/prepare_science_materials.py
"""
from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data/datasets/science-materials"
OUT = ROOT / "data/literature/science-materials-corpus.md"

QUESTION_KEYS = ("Question", "Question:")
ANSWER_KEYS = ("Answer",)
OPTION_KEYS = ("Option_A", "Option_B", "Option_C", "Option_D", "Option_E", "Option_F")


def cell(row: dict, *keys: str) -> str:
    for k in keys:
        v = row.get(k)
        if v is not None and str(v).strip():
            return str(v).strip()
    return ""


def expand_choice(row: dict) -> str | None:
    q = cell(row, *QUESTION_KEYS)
    ans = cell(row, *ANSWER_KEYS)
    if not q or not ans:
        return None
    parts = [f"## 问：{q}\n"]
    opts = {}
    for k in OPTION_KEYS:
        v = cell(row, k)
        if v:
            letter = k.split("_")[1]
            opts[letter] = v
            parts.append(f"{letter}. {v}")
    # 答案可能是 "B" 或 "B," 或 "B,C"（多选）
    letters = [c.strip().upper() for c in ans.replace("，", ",").split(",") if c.strip()]
    resolved = [opts.get(c, c) for c in letters]
    answer_text = "；".join(f"{c}. {v}" for c, v in zip(letters, resolved))
    parts.append(f"\n答：{answer_text}")
    src = cell(row, "source_ref", "contributor")
    if src:
        parts.append(f"\n来源：HF deep-principle/science_materials（MIT）；参考：{src[:150]}")
    return "\n".join(parts)


def expand_structured(row: dict, name: str) -> str | None:
    q = cell(row, "Question", "smiles", "Peak positions")
    a = cell(row, "Answer", "corrosion_status", "Unsafe", "Ground truth - Crystal system", "Ground truth-a")
    if not q or not a:
        return None
    label = {
        "corrosion-prediction": "腐蚀状态",
        "materials-safety-classification": "安全性（Unsafe）",
        "polymer-tg-prediction": "玻璃化转变温度 Tg（℃）",
        "pxrd-crystal-system-classification": "晶体体系",
        "pxrd-lattice-prediction": "晶格常数",
    }.get(name, "目标属性")
    src = cell(row, "source_ref")
    out = f"## 问：{name} 任务中，输入 {q[:200]}，其{label}是什么？\n\n答：{a}"
    if src:
        out += f"\n\n来源：HF deep-principle/science_materials（MIT）；参考：{src[:150]}"
    return out


def main() -> None:
    if not SRC.exists():
        print(f"找不到 {SRC}，请先下载数据集")
        return
    lines = [
        "# 材料科学细分知识库（HF: deep-principle/science_materials, MIT）\n",
        "> 来源：https://hf-mirror.com/datasets/deep-principle/science_materials（MIT 许可）\n",
        "> 内容：电池电解质、MOF 合成与水稳定性、生物材料、复合材料、腐蚀、聚合物 Tg、PXRD 晶系/晶格等 12 个主题。\n",
        "> 说明：选择题已展开为完整题干+选项+答案；结构化数据转为问答对，保留原始来源字段。\n",
    ]
    total = 0
    for csv_path in sorted(SRC.glob("*.csv")):
        name = csv_path.stem
        count = 0
        with csv_path.open(encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                item = expand_choice(row) or expand_structured(row, name)
                if item:
                    lines.append("\n" + item + "\n")
                    count += 1
        print(f"  {name}: {count} 条")
        total += count
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"完成：共 {total} 条 → {OUT}（{OUT.stat().st_size / 1e6:.2f} MB）")


if __name__ == "__main__":
    main()
