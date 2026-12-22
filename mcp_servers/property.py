"""材料属性能力 MCP server（:8107）。

# ##20261219 qing.zhou [PROJECT-ONLY] [CAPABILITY-LAYER]
# Materials Project 在这里作为内部数据 Provider 使用，不再单独暴露低层
# CRUD 工具或 8110 端口。对外只提供面向研发动作的语义能力：
# - discover_materials：单材料档案 / 条件筛选
# - compare_materials：多材料性质矩阵与确定性差异
# - predict_property：本地训练模型预测（旧能力保持兼容）
"""
from __future__ import annotations

import json
import pickle
import re
import sys
from pathlib import Path
from typing import Any

from mcp_servers._compat import make_server, register_tools, run_stdio

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agent.featurize import featurize  # noqa: E402
from agent.materials_capabilities import (  # noqa: E402
    compare_materials,
    discover_materials,
)

_MODEL_CACHE: dict[str, Any] = {}


def _load_model(target: str, model_dir: Path):
    cache_key = (str(model_dir.resolve()), target)
    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]
    pkl = model_dir / f"{target}_rf.pkl"
    if not pkl.exists():
        return None
    with pkl.open("rb") as f:
        model = pickle.load(f)
    _MODEL_CACHE[cache_key] = model
    return model


def predict_property(
    formula: str,
    target: str = "band_gap",
    model_path: str | None = None,
) -> dict[str, Any]:
    """预测给定成分的目标属性，返回真实模型预测值 + 来源 + 误差说明。"""
    target = str(target or "band_gap").strip()
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", target) or target in {".", ".."}:
        return {
            "status": "invalid_target",
            "formula": formula,
            "target": target,
            "value": None,
            "unit": None,
            "source": None,
            "message": "target 只能包含字母、数字、下划线、点和短横线",
        }
    mdir = Path(model_path).expanduser() if model_path else ROOT / "models"
    meta_file = mdir / f"{target}_meta.json"

    if not meta_file.exists():
        return {
            "status": "not_trained",
            "formula": formula,
            "target": target,
            "value": None,
            "unit": None,
            "source": None,
            "message": (
                f"本地尚无 {target} 预测模型。请先运行 "
                f"python scripts/train_bandgap.py。"
            ),
        }

    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    model = _load_model(target, mdir)
    if model is None:
        return {
            "status": "model_missing",
            "formula": formula, "target": target, "value": None,
            "source": None,
            "message": f"元数据存在但模型文件缺失：models/{target}_rf.pkl",
        }

    features = featurize(formula).reshape(1, -1)
    value = float(model.predict(features)[0])

    return {
        "status": "ok",
        "formula": formula,
        "target": target,
        "value": round(value, 3),
        "unit": meta.get("unit"),
        "model": meta.get("model"),
        "source": f"local_model:{target}_rf.pkl",
        "source_data": meta.get("source"),
        "test_r2": meta.get("test_r2"),
        "test_mae": meta.get("test_mae"),
        "caveat": (
            f"基于成分特征的随机森林预测，测试集 R²={meta.get('test_r2')}、"
            f"MAE={meta.get('test_mae')} eV。未使用晶体结构特征，误差需如实说明。"
        ),
    }


mcp = make_server("materials-property")
register_tools(
    mcp,
    {
        "predict_property_tool": predict_property,
        "discover_materials": discover_materials,
        "compare_materials": compare_materials,
    },
)


if __name__ == "__main__":
    run_stdio(mcp)
