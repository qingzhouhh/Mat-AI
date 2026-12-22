"""把 COD（Crystallography Open Database）镜像数据转成 RAG 可用资产。

输入：
  data/datasets/cod/crystallography_dict.json  (44580 行俄英段落翻译 JSONL, HF ascolda)
  data/datasets/cod/COD_xrd_patterns_1000.pt    (1000×4500 已归一化强度矩阵, HF ohlstrom)

输出：
  data/literature/cod-crystallography-glossary.md  (最多 400 条俄英对照 RAG 片段)
  data/datasets/cod/XRD_README.md                  (张量资产说明)

说明：
  - 俄文条目过滤，只保留含明确英文化学式/术语的条目；原文件不是纯术语表
  - XRD 张量已由本机 torch 审计；没有 2θ 轴元数据，且有 9 条全零行
  - 所有条目带来源标注

用法：python scripts/prepare_cod.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data/datasets/cod"
OUT = ROOT / "data/literature/cod-crystallography-glossary.md"

# 化学/晶体学高频术语，命中才纳入（过滤掉纯俄文描述性句子）
TERM_HINT = re.compile(
    r"\b(structure|crystal|formula|lattice|space group|refinement|atom|oxygen|"
    r"titanium|niobium|silicate|phosphate|oxide|symmetry|diffraction|cell|"
    r"Na\d|Ti\d|Nb\d|Si\d|O\d|Fe\d)\b",
    re.I,
)


def main() -> None:
    src = SRC / "crystallography_dict.json"
    if not src.exists():
        print(f"找不到 {src}")
        return

    lines = []
    count = 0
    seen: set[str] = set()
    for line in src.read_text(encoding="utf-8").splitlines():
        try:
            tr = json.loads(line).get("translation", {})
        except json.JSONDecodeError:
            continue
        en = (tr.get("en") or "").strip()
        ru = (tr.get("ru") or "").strip()
        if not en or len(en) > 200 or not TERM_HINT.search(en):
            continue
        key = en[:60]
        if key in seen:
            continue
        seen.add(key)
        lines.append(f"## 问：结晶学术语/描述 \"{en[:120]}\" 是什么意思？\n\n"
                     f"答：俄文原文为 \"{ru[:200]}\"。该条目来自 COD 晶体学开放数据库的俄英对照术语库。\n\n"
                     f"来源：HF ascolda/ru_en_Crystallography_and_Spectroscopy（源自 COD）\n")
        count += 1
        if count >= 400:  # 控制规模，避免索引膨胀
            break

    header = (
        "# COD 结晶学术语库（俄英对照）\n\n"
        "> 来源：HF `ascolda/ru_en_Crystallography_and_Spectroscopy`（44,580 条俄英对照，源自 Crystallography Open Database）\n"
        "> 说明：筛选含晶体学/化学式的术语条目，转为问答格式；保留俄英对照便于术语查阅。\n\n"
    )
    OUT.write_text(header + "\n".join(lines), encoding="utf-8")
    print(f"完成：{count} 条术语 → {OUT}（{OUT.stat().st_size/1e6:.2f} MB）")

    # XRD 张量数据说明
    xrd_readme = SRC / "XRD_README.md"
    xrd_readme.write_text(
        "# COD XRD 图谱数据集（原始资产存档）\n\n"
        "- 文件：`COD_xrd_patterns_1000.pt`（18,021,141 bytes）\n"
        "- 来源记录：HF `ohlstrom/Crystallography-Open-Database-XRD-Patterns`（COD 镜像）\n"
        "- SHA-256：`3a7be9751573c899e1de443c7500383432e81071ea3142b133bde1323204136c`\n"
        "- 格式：可用 `torch.load(..., weights_only=True)` 读取的 `dict`\n"
        "- 结构：`patterns` 为 `float32` tensor，shape `[1000, 4500]`；`filenames` 为 1000 个唯一 `.cif` 名称\n"
        "- 数值：全部有限，范围 `[0, 1]`；有 9 条全零行\n"
        "- 关键限制：没有内嵌 2θ 轴、步长、仪器或归一化元数据，不能直接当作真实 x 轴已标定的 XRD 曲线\n"
        "- 用途：补做 2θ 网格和许可证审计后，作为 XRD 图案匹配/预训练候选资产\n"
        "- 注意：这不是 RAG 语料，不要放进 `data/literature/`；本地尚无已核验许可证记录。详见 `docs/COD_RAW_ASSET_AUDIT_20261220.md`\n",
        encoding="utf-8",
    )
    print(f"XRD 说明 → {xrd_readme}")


if __name__ == "__main__":
    main()
