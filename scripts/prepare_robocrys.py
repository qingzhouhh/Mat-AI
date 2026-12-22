"""把 MaterialsAI/finetuning_llm 的 robocrys 结构描述转成 RAG 语料。

robocrys 是 Materials Project 晶体的自然语言结构描述（英文），
每条含成分、晶系、空间群、配位、键长等，正好补齐"结构/成分"类问题。

用法：python scripts/prepare_robocrys.py
输出：data/literature/materials-structures.md
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data/datasets/materialsai-finetune.json"
OUT = ROOT / "data/literature/materials-structures.md"
MP_URL = "https://materialsproject.org/materials/{mpid}"


def formula_from_robocrys(text: str) -> str:
    """从首句提取化学式，如 'LiCH₂O₃ crystallizes...' -> 'LiCH2O3'。"""
    first = text.split(" crystallizes")[0].strip()
    # 把 unicode 下标转成普通数字
    sub = "₀₁₂₃₄₅₆₇₈₉"
    table = str.maketrans(sub, "0123456789")
    return first.translate(table)


def main() -> None:
    data = json.loads(SRC.read_text(encoding="utf-8"))
    lines = [
        "# 晶体结构描述知识库",
        "",
        "> 来源：MaterialsAI/finetuning_llm（Materials Project 的 robocrys 结构描述）",
        "> 每条含化学式、晶系、空间群、配位环境与键长，用于成分/结构类问题溯源。",
        "",
    ]
    count = 0
    for mpid, rec in data.items():
        desc = rec.get("robocrys", "").strip()
        if not desc:
            continue
        formula = formula_from_robocrys(desc)
        # unicode 下标统一转普通数字，便于检索
        sub = "₀₁₂₃₄₅₆₇₈₉"
        desc = desc.translate(str.maketrans(sub, "0123456789"))
        lines += [
            f"## 问：{formula} 的晶体结构是什么？",
            "",
            f"答：{desc}",
            "",
            f"来源：{MP_URL.format(mpid=mpid)}（Materials Project ID: {mpid}）",
            "",
        ]
        count += 1

    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"生成 {count} 条结构描述 → {OUT}（{OUT.stat().st_size / 1e6:.1f} MB）")


if __name__ == "__main__":
    main()
