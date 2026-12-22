"""用真实 Materials Project 带隙数据训练属性预测模型。

数据源：vinven7/materials-bandgap-prediction（HF-Mirror）
       原始来自 Materials Project 的 DFT 计算带隙（eV），含 train/test 划分。
特征：从化学式解析的元素组成统计（原子序数/电负性/原子量的均值、方差、极值等）。
模型：RandomForestRegressor（sklearn，纯 CPU，秒级训练）。

用法：python scripts/train_bandgap.py
输出：models/band_gap_model.json（含模型参数 + 测试集指标 + 样本预测）
      models/band_gap_meta.json（供 predict_property 工具读取）
"""
from __future__ import annotations

import ast
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT))

from agent.featurize import parse_formula, featurize  # noqa: E402


def unpack(df: pd.DataFrame) -> tuple[list[str], list[float]]:
    """每行含 10 个 chemical formula + 10 个 band gap，展开为样本对。"""
    formulas, values = [], []
    for _, row in df.iterrows():
        try:
            fs = ast.literal_eval(row["formula"])
            ys = ast.literal_eval(row["completion"])
        except (ValueError, SyntaxError):
            continue
        if isinstance(fs, list) and isinstance(ys, list) and len(fs) == len(ys):
            formulas.extend(str(f) for f in fs)
            values.extend(float(y) for y in ys)
    return formulas, values


def main() -> None:
    tr = pd.read_parquet(ROOT / "data/datasets/bandgap_train.parquet")
    te = pd.read_parquet(ROOT / "data/datasets/bandgap_test.parquet")
    xtr_f, ytr = unpack(tr)
    xte_f, yte = unpack(te)
    print(f"展开样本：train={len(ytr)}, test={len(yte)}")

    Xtr = np.vstack([featurize(f) for f in xtr_f])
    Xte = np.vstack([featurize(f) for f in xte_f])
    ytr, yte = np.array(ytr), np.array(yte)

    model = RandomForestRegressor(
        n_estimators=200, max_depth=12, min_samples_leaf=2,
        random_state=42, n_jobs=2,
    )
    model.fit(Xtr, ytr)

    # 导出模型供 predict_property 工具实时调用
    pkl = ROOT / "models/band_gap_rf.pkl"
    with pkl.open("wb") as f:
        pickle.dump(model, f)
    print(f"模型文件：{pkl}（{pkl.stat().st_size / 1e6:.1f} MB）")

    pred = model.predict(Xte)
    r2 = float(r2_score(yte, pred))
    mae = float(mean_absolute_error(yte, pred))
    print(f"测试集 R² = {r2:.3f}  MAE = {mae:.3f} eV  (样本 {len(yte)})")

    # 存一份可审计的模型元数据 + 样本预测（不是假随机数）
    demo = [
        {"formula": f, "actual": round(float(y), 3), "predicted": round(float(p), 3)}
        for f, y, p in list(zip(xte_f, yte, pred))[:20]
    ]
    out = ROOT / "models/band_gap_model.json"
    out.write_text(json.dumps({
        "model": "RandomForestRegressor",
        "n_estimators": 200, "max_depth": 12,
        "features": "元素数/原子序数/电负性/原子量的均值+标准差+极值+原子总数（11维）",
        "train_samples": len(ytr), "test_samples": len(yte),
        "test_r2": round(r2, 4), "test_mae_ev": round(mae, 4),
        "source": "vinven7/materials-bandgap-prediction (Materials Project DFT band gaps)",
        "demo_predictions": demo,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    meta = {
        "model": "RandomForestRegressor(MP-bandgap)",
        "target": "band_gap",
        "unit": "eV",
        "test_r2": round(r2, 4),
        "test_mae": round(mae, 4),
        "n_samples": len(ytr),
        "source": "data/datasets/bandgap_train.parquet (Materials Project via HF-Mirror)",
        "note": "真实训练：测试集 R²/MAE 见 band_gap_model.json。预测值来自成分特征的随机森林，含误差需说明。",
    }
    (ROOT / "models/band_gap_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"模型报告：{out}")
    print(f"工具元数据：{ROOT / 'models/band_gap_meta.json'}")


if __name__ == "__main__":
    main()
