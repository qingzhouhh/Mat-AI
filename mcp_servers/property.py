"""材料属性能力 MCP server（:8107）。

# ##20261219 qing.zhou [PROJECT-ONLY] [CAPABILITY-LAYER]
# Materials Project 在这里作为内部数据 Provider 使用，不再单独暴露低层
# CRUD 工具或 8110 端口。对外只提供面向研发动作的语义能力：
# - discover_materials：单材料档案 / 条件筛选
# - compare_materials：多材料性质矩阵与确定性差异
# - predict_property：本地训练模型预测（旧能力保持兼容）
# - query_materials_data / query_jarvis_material / query_starrydata2_curves：
#   默认 fail-closed 的本地材料数据服务
"""
from __future__ import annotations

import hashlib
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
from mcp_servers.materials_data_tools import (  # noqa: E402
    query_jarvis_material,
    query_materials_data,
    query_starrydata2_curves,
)

_MODEL_CACHE: dict[str, Any] = {}


def _is_pinned_bandgap_model_dir(model_path: str | None) -> bool:
    """Only the project's frozen model directory uses the pinned SHA contract."""
    if not model_path:
        return True
    try:
        return Path(model_path).expanduser().resolve() == (ROOT / "models").resolve()
    except OSError:
        return False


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


def _legacy_predict_property(
    formula: str,
    target: str = "band_gap",
    model_path: str | None = None,
) -> dict[str, Any]:
    """Historical component-only model call retained for non-BandGap targets.

    BandGap calls go through ``predict_property`` and its fail-closed input
    guard.  This helper also gives the guard a non-recursive inference sink.
    """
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


def predict_property(
    formula: str,
    target: str = "band_gap",
    model_path: str | None = None,
    check_only: bool = False,
    context: dict[str, Any] | None = None,
    trace_id: str | None = None,
) -> dict[str, Any]:
    """Predict a property with fail-closed admission for the BandGap RF.

    The response keeps the historical ``status=ok`` / ``value`` fields for
    supported BandGap calls, while also carrying applicability, model hash,
    input fingerprint, trace ID and explicit scientific-validity boundaries.
    Rejected calls never reach the model and use stable rejection statuses.
    """
    normalized_target = str(target or "band_gap").strip()
    if normalized_target != "band_gap":
        return _legacy_predict_property(
            formula,
            target=normalized_target,
            model_path=model_path,
        )
    from model_services.bandgap_input_guard import (
        BandGapInputGuard,
        guarded_predict_bandgap,
    )

    if _is_pinned_bandgap_model_dir(model_path):
        return guarded_predict_bandgap(
            formula,
            target=normalized_target,
            model_path=model_path or None,
            legacy_status=True,
            check_only=bool(check_only),
            context=context,
            trace_id=trace_id,
        )

    custom_dir = Path(str(model_path)).expanduser().resolve()
    custom_model = custom_dir / "band_gap_rf.pkl"
    custom_model_hash = (
        hashlib.sha256(custom_model.read_bytes()).hexdigest()
        if custom_model.is_file()
        else None
    )
    if check_only:
        result = guarded_predict_bandgap(
            formula,
            target=normalized_target,
            model_path=custom_dir,
            # A non-production candidate is pinned only for this isolated
            # read-only applicability check; it is never treated as the
            # production manifest hash.
            expected_model_sha256=custom_model_hash or ("0" * 64),
            legacy_status=True,
            check_only=True,
            context=context,
            trace_id=trace_id,
        )
        result = dict(result)
        result["model_hash_pinned"] = False
        result["warning_codes"] = sorted(set([
            *result.get("warning_codes", []),
            "custom_model_path_not_pinned_to_production_manifest",
        ]))
        return result

    # Explicit non-production model paths are retained for isolated candidate
    # evaluation, but still pass through the same input guard.  They must never
    # claim the production model's pinned-hash status.
    guard_result = BandGapInputGuard(ROOT).evaluate(
        formula,
        context=context,
        source="mcp_property_custom_model",
        trace_id=trace_id,
    )
    if not guard_result["ok"]:
        return guarded_predict_bandgap(
            formula,
            target=normalized_target,
            model_path=model_path,
            legacy_status=True,
            context=context,
            trace_id=guard_result["trace_id"],
        )
    raw = _legacy_predict_property(
        formula,
        target=normalized_target,
        model_path=model_path,
    )
    if str(raw.get("status") or "") != "ok":
        return raw
    model_hash = custom_model_hash
    raw.update({
        "schema_version": "mat-ai/bandgap-guarded-prediction/v1",
        "prediction_status": "prediction_available",
        "prediction": raw.get("value"),
        "model_id": "band_gap_rf",
        "model_version": f"sha256:{model_hash}" if model_hash else None,
        "model_weight_hash": model_hash,
        "model_hash_pinned": False,
        "feature_schema_version": guard_result["feature_schema_version"],
        "input_fingerprint": hashlib.sha256(json.dumps(
            {"formula": str(formula or "").strip()},
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")).hexdigest(),
        "applicability_status": "accepted",
        "trace_id": guard_result["trace_id"],
        "reason_codes": [],
        "warning_codes": sorted(set([
            *guard_result.get("warning_codes", []),
            "custom_model_path_not_pinned_to_production_manifest",
        ])),
        "evidence_refs": guard_result.get("evidence_refs", []),
        "scientific_validity_verified": False,
        "independent_validation": False,
        "uncertainty": None,
        "uncertainty_status": "unavailable",
    })
    return raw


mcp = make_server("materials-property")
register_tools(
    mcp,
    {
        "predict_property_tool": predict_property,
        "discover_materials": discover_materials,
        "compare_materials": compare_materials,
        "query_materials_data": query_materials_data,
        "query_jarvis_material": query_jarvis_material,
        "query_starrydata2_curves": query_starrydata2_curves,
    },
)


if __name__ == "__main__":
    run_stdio(mcp)
