"""Band-gap prediction service and training-data audit."""
from __future__ import annotations

import ast
import hashlib
import json
import math
import statistics
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from model_services.common import now_iso, sha256_file, sha256_json


ROOT = Path(__file__).resolve().parents[1]
BANDGAP_SCHEMA = "mat-ai/bandgap-service-result/v1"
BANDGAP_AUDIT_SCHEMA = "mat-ai/bandgap-data-audit/v1"
BANDGAP_EVALUATION_SCHEMA = "mat-ai/bandgap-independent-evaluation/v1"
BANDGAP_TRAINING_SCHEMA = "mat-ai/bandgap-training-run/v1"

BANDGAP_MODEL_NAME = "RandomForestRegressor"
BANDGAP_TRAINING_CONFIG = {
    "n_estimators": 200,
    "max_depth": 12,
    "min_samples_leaf": 2,
    "random_state": 42,
    "n_jobs": 2,
}


def _parse_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    if not isinstance(value, str):
        return []
    try:
        parsed = ast.literal_eval(value)
    except (SyntaxError, ValueError):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return []
    return parsed if isinstance(parsed, list) else []


def _project_relative(path: Path, root: Path) -> str:
    candidate = path.expanduser().absolute()
    root_candidate = root.expanduser().absolute()
    try:
        return candidate.relative_to(root_candidate).as_posix()
    except ValueError:
        return candidate.name


def _prediction_digest(predictions: Any) -> str:
    import numpy as np

    values = np.asarray(predictions, dtype="<f8")
    return hashlib.sha256(values.tobytes()).hexdigest()


def load_bandgap_split(path: str | Path) -> dict[str, Any]:
    """Expand a band-gap parquet split without modifying the source file."""
    import numpy as np
    import pandas as pd

    split_path = Path(path).expanduser().resolve()
    if not split_path.is_file():
        return {
            "path": split_path,
            "formulas": [],
            "targets": np.asarray([], dtype=float),
            "mpids": [],
            "issues": [{"code": "split_file_missing"}],
        }
    frame = pd.read_parquet(split_path)
    formulas: list[str] = []
    targets: list[float] = []
    mpids: list[str | None] = []
    skipped_rows = 0
    skipped_items = 0
    columns = set(str(column) for column in frame.columns)
    for row in frame.to_dict("records"):
        row_formulas = _parse_list(row.get("formula"))
        row_targets = _parse_list(row.get("completion"))
        row_mpids = _parse_list(row.get("mpid")) if "mpid" in columns else []
        if (
            not row_formulas
            or len(row_formulas) != len(row_targets)
            or row_mpids and len(row_mpids) != len(row_formulas)
        ):
            skipped_rows += 1
            continue
        for index, (formula, target) in enumerate(zip(row_formulas, row_targets)):
            try:
                value = float(target)
            except (TypeError, ValueError):
                skipped_items += 1
                continue
            if not math.isfinite(value) or not str(formula).strip():
                skipped_items += 1
                continue
            formulas.append(str(formula).strip())
            targets.append(value)
            mpids.append(str(row_mpids[index]) if row_mpids else None)
    issues: list[dict[str, Any]] = []
    if skipped_rows:
        issues.append({"code": "malformed_rows_skipped", "count": skipped_rows})
    if skipped_items:
        issues.append({"code": "invalid_items_skipped", "count": skipped_items})
    return {
        "path": split_path,
        "formulas": formulas,
        "targets": np.asarray(targets, dtype=float),
        "mpids": mpids,
        "issues": issues,
    }


def _bandgap_feature_matrix(formulas: list[str]) -> Any:
    import numpy as np

    from agent.featurize import featurize

    return np.vstack([featurize(formula) for formula in formulas])


def _regression_metrics(actual: Any, predicted: Any) -> dict[str, float]:
    import numpy as np
    from sklearn.metrics import mean_absolute_error, r2_score

    actual_array = np.asarray(actual, dtype=float)
    predicted_array = np.asarray(predicted, dtype=float)
    errors = np.abs(predicted_array - actual_array)
    if len(actual_array) > 1:
        r2 = float(r2_score(actual_array, predicted_array))
    else:
        r2 = 0.0
    return {
        "r2": r2,
        "mae": float(mean_absolute_error(actual_array, predicted_array)),
        "rmse": float(np.sqrt(np.mean((predicted_array - actual_array) ** 2))),
        "median_absolute_error": float(np.median(errors)),
        "p90_absolute_error": float(np.quantile(errors, 0.90)),
        "bias": float(np.mean(predicted_array - actual_array)),
    }


def _predict_bandgap_values(model: Any, features: Any) -> Any:
    """Predict in one worker so forest summation order is reproducible."""
    import numpy as np

    has_n_jobs = hasattr(model, "n_jobs")
    previous_n_jobs = getattr(model, "n_jobs", None) if has_n_jobs else None
    if has_n_jobs:
        model.n_jobs = 1
    try:
        return np.asarray(model.predict(features), dtype=float)
    finally:
        if has_n_jobs:
            model.n_jobs = previous_n_jobs


def train_bandgap_candidate(
    root: str | Path | None = None,
    output_dir: str | Path | None = None,
    *,
    train_path: str | Path | None = None,
    test_path: str | Path | None = None,
) -> dict[str, Any]:
    """Train a deterministic BandGap model into an explicit output directory."""
    import numpy as np
    import pandas as pd
    from sklearn.ensemble import RandomForestRegressor

    root_path = Path(root or ROOT).expanduser().resolve()
    output_path = Path(output_dir or root_path / "models").expanduser().resolve()
    train_file = Path(
        train_path or root_path / "data/datasets/bandgap_train.parquet"
    ).expanduser().resolve()
    test_file = Path(
        test_path or root_path / "data/datasets/bandgap_test.parquet"
    ).expanduser().resolve()
    train_split = load_bandgap_split(train_file)
    test_split = load_bandgap_split(test_file)
    if not train_split["formulas"] or not test_split["formulas"]:
        return {
            "schema_version": BANDGAP_TRAINING_SCHEMA,
            "generated_at": now_iso(),
            "status": "requires_live_dataset",
            "ok": False,
            "issues": train_split["issues"] + test_split["issues"],
            "model_modified": False,
        }

    x_train = _bandgap_feature_matrix(train_split["formulas"])
    x_test = _bandgap_feature_matrix(test_split["formulas"])
    y_train = train_split["targets"]
    y_test = test_split["targets"]
    model = RandomForestRegressor(**BANDGAP_TRAINING_CONFIG)
    model.fit(x_train, y_train)
    predictions = _predict_bandgap_values(model, x_test)
    metrics = _regression_metrics(y_test, predictions)

    output_path.mkdir(parents=True, exist_ok=True)
    model_path = output_path / "band_gap_rf.pkl"
    report_path = output_path / "band_gap_model.json"
    meta_path = output_path / "band_gap_meta.json"
    production_model_dir = (root_path / "models").resolve()
    with model_path.open("wb") as handle:
        import pickle

        pickle.dump(model, handle)

    demo = [
        {
            "formula": formula,
            "actual": round(float(actual), 3),
            "predicted": round(float(predicted), 3),
        }
        for formula, actual, predicted in list(
            zip(test_split["formulas"], y_test, predictions)
        )[:20]
    ]
    report_payload = {
        "model": BANDGAP_MODEL_NAME,
        "n_estimators": BANDGAP_TRAINING_CONFIG["n_estimators"],
        "max_depth": BANDGAP_TRAINING_CONFIG["max_depth"],
        "features": (
            "元素数/原子序数/电负性/原子量的均值+标准差+极值+原子总数（11维）"
        ),
        "train_samples": len(y_train),
        "test_samples": len(y_test),
        "test_r2": round(metrics["r2"], 4),
        "test_mae_eV": round(metrics["mae"], 4),
        "source": (
            "vinven7/materials-bandgap-prediction "
            "(Materials Project DFT band gaps)"
        ),
        "demo_predictions": demo,
    }
    report_path.write_text(
        json.dumps(report_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    meta = {
        "model": "RandomForestRegressor(MP-bandgap)",
        "target": "band_gap",
        "unit": "eV",
        "test_r2": round(metrics["r2"], 4),
        "test_mae": round(metrics["mae"], 4),
        "n_samples": len(y_train),
        "source": (
            "data/datasets/bandgap_train.parquet "
            "(Materials Project via HF-Mirror)"
        ),
        "note": (
            "真实训练：测试集 R²/MAE 见 band_gap_model.json。"
            "预测值来自成分特征的随机森林，含误差需说明。"
        ),
    }
    meta_path.write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return {
        "schema_version": BANDGAP_TRAINING_SCHEMA,
        "generated_at": now_iso(),
        "status": "trained",
        "ok": True,
        "training_config": {
            "model": BANDGAP_MODEL_NAME,
            **BANDGAP_TRAINING_CONFIG,
        },
        "train_samples": len(y_train),
        "test_samples": len(y_test),
        "metrics": metrics,
        "prediction_vector_sha256": _prediction_digest(predictions),
        "output_dir": _project_relative(output_path, root_path),
        "files": {
            "model": _project_relative(model_path, root_path),
            "metadata": _project_relative(meta_path, root_path),
            "report": _project_relative(report_path, root_path),
            "model_sha256": sha256_file(model_path),
        },
        "issues": train_split["issues"] + test_split["issues"],
        "production_weights_modified": output_path == production_model_dir,
    }


def evaluate_bandgap_model(
    root: str | Path | None = None,
    *,
    model_dir: str | Path | None = None,
    test_path: str | Path | None = None,
) -> dict[str, Any]:
    """Re-evaluate the frozen local BandGap model on its independent test split."""
    import pickle

    root_path = Path(root or ROOT).expanduser().resolve()
    model_path_dir = Path(model_dir or root_path / "models").expanduser().absolute()
    model_path = model_path_dir / "band_gap_rf.pkl"
    meta_path = model_path_dir / "band_gap_meta.json"
    test_file = Path(
        test_path or root_path / "data/datasets/bandgap_test.parquet"
    ).expanduser().resolve()
    issues: list[dict[str, Any]] = []
    if not model_path.is_file():
        issues.append({"code": "model_file_missing"})
    if not meta_path.is_file():
        issues.append({"code": "model_metadata_missing"})
    test_split = load_bandgap_split(test_file)
    issues.extend(test_split["issues"])
    if issues or not test_split["formulas"]:
        return {
            "schema_version": BANDGAP_EVALUATION_SCHEMA,
            "generated_at": now_iso(),
            "status": "requires_live_model" if not model_path.is_file() else "needs_review",
            "ok": False,
            "issues": issues,
            "production_model_modified": False,
        }

    try:
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {
            "schema_version": BANDGAP_EVALUATION_SCHEMA,
            "generated_at": now_iso(),
            "status": "needs_review",
            "ok": False,
            "issues": [{
                "code": "model_metadata_invalid",
                "error_type": type(exc).__name__,
            }],
            "production_model_modified": False,
        }
    if not isinstance(metadata, Mapping):
        return {
            "schema_version": BANDGAP_EVALUATION_SCHEMA,
            "generated_at": now_iso(),
            "status": "needs_review",
            "ok": False,
            "issues": [{"code": "model_metadata_not_object"}],
            "production_model_modified": False,
        }
    try:
        with model_path.open("rb") as handle:
            model = pickle.load(handle)
    except Exception as exc:
        return {
            "schema_version": BANDGAP_EVALUATION_SCHEMA,
            "generated_at": now_iso(),
            "status": "needs_review",
            "ok": False,
            "issues": [{
                "code": "model_file_invalid",
                "error_type": type(exc).__name__,
            }],
            "production_model_modified": False,
        }
    x_test = _bandgap_feature_matrix(test_split["formulas"])
    predictions = _predict_bandgap_values(model, x_test)
    metrics = _regression_metrics(test_split["targets"], predictions)
    model_sha256 = sha256_file(model_path)
    declared_r2 = metadata.get("test_r2")
    declared_mae = metadata.get("test_mae")
    metadata_match = bool(
        isinstance(declared_r2, (int, float))
        and isinstance(declared_mae, (int, float))
        and abs(float(declared_r2) - metrics["r2"]) <= 5.1e-5
        and abs(float(declared_mae) - metrics["mae"]) <= 5.1e-5
    )
    status = "verified" if metadata_match else "needs_review"
    return {
        "schema_version": BANDGAP_EVALUATION_SCHEMA,
        "generated_at": now_iso(),
        "status": status,
        "ok": status == "verified",
        "task": "bandgap_prediction",
        "model": {
            "id": "band_gap_rf",
            "name": metadata.get("model"),
            "path": _project_relative(model_path, root_path),
            "sha256": model_sha256,
            "version": f"sha256:{model_sha256}",
            "target": metadata.get("target"),
            "unit": metadata.get("unit"),
        },
        "dataset": {
            "path": _project_relative(test_file, root_path),
            "sha256": sha256_file(test_file),
            "expanded_count": len(test_split["formulas"]),
            "role": "existing_independent_test_split",
            "is_new_holdout": False,
        },
        "metrics": metrics,
        "metadata_reported": {
            "test_r2": declared_r2,
            "test_mae": declared_mae,
        },
        "metadata_match": metadata_match,
        "prediction_vector_sha256": _prediction_digest(predictions),
        "uncertainty_status": "unavailable",
        "uncertainty_reason": (
            "当前模型未提供校准置信区间；不得把测试集指标改写为样本级置信度。"
        ),
        "license_status": "review_required",
        "license_note": (
            "本地训练数据来源标记为 Materials Project via HF-Mirror；"
            "再分发及正式训练许可仍需复核。"
        ),
        "boundary": (
            "复评使用已有 train/test 文件中的独立测试切分，不构成新的 Holdout；"
            "仅可用于模型服务能力验收，不代表许可已通过。"
        ),
        "issues": issues,
        "production_model_modified": False,
    }


class BandGapService:
    """Wrap the existing local RandomForest model with auditable metadata."""

    def __init__(self, model_dir: str | Path | None = None) -> None:
        self.model_dir = Path(model_dir or ROOT / "models").expanduser().absolute()
        self.model_path = self.model_dir / "band_gap_rf.pkl"
        self.meta_path = self.model_dir / "band_gap_meta.json"

    def predict(self, formula: str) -> dict[str, Any]:
        from mcp_servers.property import predict_property

        normalized_formula = str(formula or "").strip()
        input_hash = sha256_json({"formula": normalized_formula})
        model_hash = sha256_file(self.model_path)
        meta_exists = self.meta_path.is_file()
        inference_error: str | None = None
        try:
            raw = predict_property(
                normalized_formula,
                target="band_gap",
                model_path=str(self.model_dir),
            )
        except Exception as exc:
            inference_error = type(exc).__name__
            raw = {}
        raw_status = str(raw.get("status") or "error")
        if raw_status == "ok" and model_hash:
            status = "verified"
        elif raw_status in {"not_trained", "model_missing"}:
            status = "requires_live_model"
        else:
            status = "needs_review"
        prediction = raw.get("value") if status == "verified" else None
        try:
            prediction = float(prediction) if prediction is not None else None
        except (TypeError, ValueError):
            prediction = None
        result = {
            "schema_version": BANDGAP_SCHEMA,
            "generated_at": now_iso(),
            "status": status,
            "ok": status == "verified" and prediction is not None,
            "prediction": prediction,
            "unit": raw.get("unit"),
            "model_id": "band_gap_rf",
            "model_name": raw.get("model"),
            "model_version": (
                f"sha256:{model_hash}" if model_hash else None
            ),
            "model_sha256": model_hash,
            "meta_present": meta_exists,
            "input_hash": input_hash,
            "input": {"formula": normalized_formula},
            "uncertainty": None,
            "uncertainty_status": "unavailable",
            "uncertainty_reason": (
                "当前 RandomForest 包装未提供校准置信区间；"
                "不得将训练 R² 或预测离散度改写为样本级置信度。"
            ),
            "training_metrics": {
                "test_r2": raw.get("test_r2"),
                "test_mae": raw.get("test_mae"),
            },
            "source": raw.get("source"),
            "source_data": raw.get("source_data"),
            "caveat": raw.get("caveat"),
            "limitations": [
                "仅使用化学式特征，不使用晶体结构、缺陷或实验条件",
                "训练/测试指标来自模型元数据，本次服务探针不构成新的独立 Holdout 评测",
                "预测值不是实验测量值，也不能替代文献或 Materials Project 查询",
            ],
        }
        if inference_error:
            result["error_type"] = inference_error
        return result


def audit_bandgap_data(
    root: str | Path | None = None,
) -> dict[str, Any]:
    """Read the existing train/test parquet snapshots without modifying them."""
    root_path = Path(root or ROOT).expanduser().resolve()
    train_path = root_path / "data/datasets/bandgap_train.parquet"
    test_path = root_path / "data/datasets/bandgap_test.parquet"
    meta_path = root_path / "models/band_gap_meta.json"
    issues: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    try:
        import polars as pl
    except Exception as exc:
        return {
            "schema_version": BANDGAP_AUDIT_SCHEMA,
            "generated_at": now_iso(),
            "status": "unavailable",
            "ok": False,
            "issues": [{
                "code": "parquet_reader_unavailable",
                "detail": f"{type(exc).__name__}: {exc}",
            }],
        }

    def load_split(path: Path) -> dict[str, Any]:
        if not path.is_file():
            issues.append({"code": "split_file_missing", "path": str(path)})
            return {
                "path": str(path),
                "present": False,
                "expanded_count": 0,
                "mpids": [],
                "formulas": [],
                "targets": [],
            }
        frame = pl.read_parquet(path)
        records = frame.to_dicts()
        values: list[float] = []
        mpids: list[str] = []
        formulas: list[str] = []
        length_mismatches = 0
        for row in records:
            row_values = _parse_list(row.get("completion"))
            row_mpids = _parse_list(row.get("mpid"))
            row_formulas = _parse_list(row.get("formula"))
            if not (len(row_values) == len(row_mpids) == len(row_formulas)):
                length_mismatches += 1
                continue
            for value, mpid, formula in zip(
                row_values,
                row_mpids,
                row_formulas,
            ):
                try:
                    numeric = float(value)
                except (TypeError, ValueError):
                    length_mismatches += 1
                    continue
                if not math.isfinite(numeric):
                    length_mismatches += 1
                    continue
                values.append(numeric)
                mpids.append(str(mpid))
                formulas.append(str(formula))
        if length_mismatches:
            issues.append({
                "code": "row_alignment_errors",
                "path": str(path),
                "count": length_mismatches,
            })
        return {
            "path": str(path),
            "present": True,
            "sha256": sha256_file(path),
            "raw_rows": len(records),
            "columns": list(frame.columns),
            "expanded_count": len(values),
            "unique_mpid_count": len(set(mpids)),
            "unique_formula_count": len(set(formulas)),
            "duplicate_mpid_count": len(mpids) - len(set(mpids)),
            "duplicate_formula_count": len(formulas) - len(set(formulas)),
            "target_min_eV": min(values) if values else None,
            "target_max_eV": max(values) if values else None,
            "target_mean_eV": round(statistics.fmean(values), 6) if values else None,
            "mpids": mpids,
            "formulas": formulas,
            "targets": values,
        }

    train = load_split(train_path)
    test = load_split(test_path)
    train_mpids = set(train.pop("mpids"))
    test_mpids = set(test.pop("mpids"))
    train_formulas = set(train.pop("formulas"))
    test_formulas = set(test.pop("formulas"))
    train.pop("targets")
    test.pop("targets")
    overlap_mpids = sorted(train_mpids & test_mpids)
    overlap_formulas = sorted(train_formulas & test_formulas)
    if overlap_mpids:
        issues.append({
            "code": "train_test_mpid_overlap",
            "count": len(overlap_mpids),
            "sample": overlap_mpids[:10],
        })
    if overlap_formulas:
        warnings.append({
            "code": "train_test_formula_overlap",
            "count": len(overlap_formulas),
            "sample": overlap_formulas[:10],
            "note": "同化学式不同 mp-id 可能对应不同晶型；不能仅按化学式去重。",
        })

    meta = None
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            issues.append({
                "code": "model_metadata_invalid",
                "detail": f"{type(exc).__name__}: {exc}",
            })
    else:
        issues.append({"code": "model_metadata_missing"})
    if isinstance(meta, Mapping):
        declared = meta.get("n_samples")
        train_observed = int(train.get("expanded_count") or 0)
        if declared is not None and int(declared) != train_observed:
            issues.append({
                "code": "metadata_sample_count_mismatch",
                "declared": declared,
                "observed_training_split": train_observed,
            })

    data_ok = bool(
        train.get("present")
        and test.get("present")
        and int(train.get("expanded_count") or 0) > 0
        and int(test.get("expanded_count") or 0) > 0
    )
    return {
        "schema_version": BANDGAP_AUDIT_SCHEMA,
        "generated_at": now_iso(),
        "status": "verified" if data_ok else "requires_live_dataset",
        "ok": data_ok,
        "scope": "read_only_metadata_and_split_audit",
        "data_modified": False,
        "target_unit": "eV",
        "target_unit_source": "models/band_gap_meta.json",
        "train": train,
        "test": test,
        "split_overlap": {
            "mpid_count": len(overlap_mpids),
            "formula_count": len(overlap_formulas),
        },
        "model_metadata": dict(meta) if isinstance(meta, Mapping) else None,
        "license_status": "review_required",
        "license_note": (
            "上游记录为 Materials Project via HF-Mirror；"
            "再分发和训练许可仍须按源数据条款复核。"
        ),
        "issues": issues,
        "warnings": warnings,
        "boundary": (
            "该审计验证本地文件、字段、展开数量和切分重复；"
            "不替代来源许可审查或新的独立精度评测。"
        ),
    }
