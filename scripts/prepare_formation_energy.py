#!/usr/bin/env python3
"""把 formation-energy.parquet（41450 条 CIF→形成能）转成中文 RAG 语料。

只抽取结构化字段（成分/带隙/形成能），不塞 CIF 原文——避免索引被长文本淹没。
每条带来源标注（源自 MP DFT，经 4everStudent 整理）。

用法：python scripts/prepare_formation_energy.py
输出：data/literature/formation-energy-corpus.md
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "datasets" / "formation-energy.parquet"
OUT = ROOT / "data" / "literature" / "formation-energy-corpus.md"

# 抽样策略：全部转成问答会稀释检索（41450 条），按成分类型分层抽样
MAX_ENTRIES = 400


def main():
    if not SRC.exists():
        raise SystemExit(f"缺少数据文件：{SRC}")

    df = pd.read_parquet(SRC)
    rows = []
    for _, r in df.iterrows():
        try:
            a = json.loads(r["answer"]) if isinstance(r["answer"], str) else r["answer"]
        except Exception:
            continue
        comp = a.get("composition")
        fe = a.get("formation_energy")
        bg = a.get("band_gap")
        sg = a.get("spacegroup_symbol") or a.get("spacegroup_number")
        if not comp or fe is None:
            continue
        rows.append((comp, float(fe), bg, sg))

    # 去重成分 + 按形成能排序取样（覆盖稳定/不稳定两端，信息量高）
    seen = {}
    for comp, fe, bg, sg in rows:
        if comp not in seen:
            seen[comp] = (fe, bg, sg)
    uniq = [(c, *v) for c, v in seen.items()]
    uniq.sort(key=lambda x: x[1])  # 形成能从小到大

    if len(uniq) > MAX_ENTRIES:
        step = len(uniq) / MAX_ENTRIES
        picked = [uniq[int(i * step)] for i in range(MAX_ENTRIES)]
    else:
        picked = uniq

    lines = [
        "# 形成能数据集问答（Materials Project DFT）",
        "",
        f"> 来源：4everStudent/formation-energy-prediction（原始来自 Materials Project DFT 计算），",
        f"共 {len(df)} 条 CIF→形成能记录，去重后 {len(uniq)} 种成分，本文抽样 {len(picked)} 条。",
        "> 形成能（formation energy per atom）越负表示热力学越稳定。",
        "",
    ]
    for i, (comp, fe, bg, sg) in enumerate(picked, 1):
        bg_s = f"，带隙 {bg:.2f} eV" if isinstance(bg, (int, float)) and bg > 0 else ""
        sg_s = f"，空间群 {sg}" if sg else ""
        lines.append(
            f"## Q{i}：{comp} 的形成能是多少？\n"
            f"答：{comp} 的每原子形成能为 {fe:.3f} eV/atom{sg_s}{bg_s}。\n"
            f"来源：formation-energy.parquet（Materials Project DFT，条目 {i}）\n"
        )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"写出 {OUT}：{len(picked)} 条问答，{OUT.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()
