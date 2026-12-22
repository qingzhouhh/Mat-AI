"""属性预测小模型训练脚本（演示用）。

用法：python scripts/train_property.py --target band_gap
默认用 data/materials.csv 里的示例数据（若不存在则生成占位数据）。
真实项目中应替换为 Materials Project / 自有实验数据。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).resolve().parents[1]


def featurize(formula: str) -> np.ndarray:
    from mcp_servers.structure import parse_composition

    parsed = parse_composition(formula)
    if parsed.get("status") != "ok":
        return np.zeros(4)
    mass_frac = parsed["mass_fractions"]
    vals = sorted(mass_frac.values())
    vals += [0.0] * (4 - len(vals))
    return np.asarray(vals[:4], dtype=float)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="band_gap")
    args = ap.parse_args()

    csv = ROOT / "data/materials.csv"
    if not csv.exists():
        # 生成一组可复现的示例数据（仅用于演示 pipeline 跑通）
        rng = np.random.default_rng(42)
        formulas = ["SiO2", "TiO2", "ZnO", "BaTiO3", "LiCoO2", "SrTiO3", "MgO", "Al2O3"]
        rows = []
        for f in formulas:
            x = featurize(f)
            y = float(rng.uniform(0.5, 5.0))
            rows.append([f, *x, y])
        pd.DataFrame(rows, columns=["formula", "f1", "f2", "f3", "f4", args.target]).to_csv(csv, index=False)
        print(f"已生成示例数据：{csv}")

    df = pd.read_csv(csv)
    feats = np.vstack([featurize(f) for f in df["formula"]])
    if args.target not in df.columns:
        print(f"数据集中没有 {args.target} 列，跳过训练。")
        return

    model = RandomForestRegressor(n_estimators=50, random_state=42)
    model.fit(feats, df[args.target])
    score = model.score(feats, df[args.target])
    print(f"训练集 R² = {score:.3f}（样本数 {len(df)}，仅演示）")

    meta = {
        "model": "RandomForestRegressor",
        "target": args.target,
        "unit": "eV" if args.target == "band_gap" else "unknown",
        "demo_value": round(float(model.predict(feats)[0]), 3),
        "train_r2": round(float(score), 3),
        "n_samples": len(df),
    }
    out = ROOT / "models" / f"{args.target}_meta.json"
    out.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"模型元数据：{out}")


if __name__ == "__main__":
    main()
