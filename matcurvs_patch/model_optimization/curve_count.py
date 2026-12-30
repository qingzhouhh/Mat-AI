"""Governed Auto-K evaluation for deterministic and learned curve counters."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import math
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np

from matcurvs_patch.data_governance.contracts import read_json, sha256_file
from matcurvs_patch.model_optimization.contracts import (
    EVALUATION_SPLIT_NAMES,
    ModelOptimizationError,
)
from matcurvs_patch.model_optimization.dataset import load_governed_dataset
from matcurvs_patch.model_optimization.metrics import curve_count_metrics


CURVE_COUNT_MODEL_SCHEMA = "mat-ai/curve-count-regressor/v1"
CURVE_COUNT_FEATURE_NAMES = (
    "cv_count",
    "cv_confidence",
    "legend_count",
    "legend_boxes",
    "legend_rows",
    "long_span",
    "color_clusters",
    "long_component_count",
    "max_long_width_ratio",
    "plot_aspect",
    "image_aspect",
    "has_legend",
    "legend_trace_gap",
    "color_cluster_ratio",
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return float(default)
    return float(parsed) if math.isfinite(parsed) else float(default)


def extract_curve_count_signals(
    image_path: str | Path,
    *,
    axis_checkpoint: str | Path | None = None,
    legend_checkpoint: str | Path | None = None,
) -> dict[str, Any]:
    """Run the existing Auto-K signal extractor and serialize auditable features."""
    from matcurvs_patch.curve_count_cv import estimate_curve_count

    path = Path(image_path)
    kwargs: dict[str, Any] = {}
    if axis_checkpoint is not None:
        kwargs["axis_checkpoint"] = str(axis_checkpoint)
    if legend_checkpoint is not None:
        kwargs["legend_checkpoint"] = str(legend_checkpoint)
    try:
        raw = estimate_curve_count(str(path), **kwargs)
    except Exception as exc:
        raise ModelOptimizationError(
            "curve_count_signal_extraction_failed",
            f"{type(exc).__name__}: {exc}",
        ) from exc
    if not isinstance(raw, Mapping):
        raise ModelOptimizationError(
            "curve_count_signal_invalid",
            "curve count extractor must return an object",
        )
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ModelOptimizationError(
            "curve_count_image_unreadable",
            f"cannot read image: {path}",
        )
    plot_box = [int(value) for value in (raw.get("plot_box") or [0, 0, 1, 1])]
    if len(plot_box) != 4:
        plot_box = [0, 0, image.shape[1], image.shape[0]]
    x0, y0, x1, y1 = plot_box
    plot_width = max(1, x1 - x0)
    plot_height = max(1, y1 - y0)
    legend = raw.get("legend") if isinstance(raw.get("legend"), Mapping) else {}
    trace = raw.get("trace") if isinstance(raw.get("trace"), Mapping) else {}
    components = trace.get("long_components") if isinstance(trace.get("long_components"), list) else []
    widths = [
        _safe_float(item.get("width"))
        for item in components
        if isinstance(item, Mapping)
    ]
    legend_count = max(0, int(_safe_float(legend.get("count"))))
    long_span = max(0, int(_safe_float(trace.get("long_span"))))
    color_clusters = max(0, int(_safe_float(trace.get("color_clusters"))))
    cv_count = max(1, int(_safe_float(raw.get("curve_count"), 1.0)))
    cv_confidence = float(np.clip(_safe_float(raw.get("confidence")), 0.0, 1.0))
    features = {
        "cv_count": float(cv_count),
        "cv_confidence": cv_confidence,
        "legend_count": float(legend_count),
        "legend_boxes": float(max(0, int(_safe_float(legend.get("boxes"))))),
        "legend_rows": float(max(0, int(_safe_float(legend.get("rows"))))),
        "long_span": float(long_span),
        "color_clusters": float(color_clusters),
        "long_component_count": float(len(components)),
        "max_long_width_ratio": float(
            min(2.0, max(widths) / plot_width) if widths else 0.0
        ),
        "plot_aspect": float(plot_width / max(1, plot_height)),
        "image_aspect": float(image.shape[1] / max(1, image.shape[0])),
        "has_legend": float(legend_count >= 1),
        "legend_trace_gap": float(abs(legend_count - long_span)),
        "color_cluster_ratio": float(
            color_clusters / max(1, long_span or cv_count)
        ),
    }
    return {
        "raw": dict(raw),
        "features": features,
        "plot_box": plot_box,
        "cv_count": cv_count,
        "cv_confidence": cv_confidence,
        "source": str(raw.get("source") or "cv_legend_long_span_hue"),
    }


def curve_count_feature_vector(signals: Mapping[str, Any]) -> list[float]:
    features = signals.get("features") or {}
    return [
        _safe_float((features or {}).get(name))
        for name in CURVE_COUNT_FEATURE_NAMES
    ]


def load_curve_count_model(path: str | Path) -> tuple[dict[str, Any], str, dict[str, Any]]:
    model_path = Path(path)
    if not model_path.is_file():
        raise ModelOptimizationError(
            "curve_count_model_missing",
            f"curve count model does not exist: {model_path}",
        )
    payload = read_json(model_path)
    if not isinstance(payload, Mapping):
        raise ModelOptimizationError(
            "curve_count_model_invalid",
            "curve count model must be a JSON object",
        )
    if payload.get("schema_version") != CURVE_COUNT_MODEL_SCHEMA:
        raise ModelOptimizationError(
            "curve_count_model_schema_mismatch",
            "curve count model has an unexpected schema_version",
        )
    if list(payload.get("feature_names") or []) != list(CURVE_COUNT_FEATURE_NAMES):
        raise ModelOptimizationError(
            "curve_count_model_features_mismatch",
            "curve count model feature contract does not match",
        )
    weights = payload.get("weights")
    if not isinstance(weights, list) or len(weights) != len(CURVE_COUNT_FEATURE_NAMES):
        raise ModelOptimizationError(
            "curve_count_model_weights_invalid",
            "curve count model weights have the wrong shape",
        )
    try:
        parsed_weights = [float(value) for value in weights]
        intercept = float(payload.get("intercept") or 0.0)
    except (TypeError, ValueError) as exc:
        raise ModelOptimizationError(
            "curve_count_model_weights_invalid",
            "curve count model weights must be numeric",
        ) from exc
    if not np.isfinite(intercept) or not all(np.isfinite(value) for value in parsed_weights):
        raise ModelOptimizationError(
            "curve_count_model_weights_invalid",
            "curve count model weights must be finite",
        )
    model = {
        "schema_version": CURVE_COUNT_MODEL_SCHEMA,
        "feature_names": list(CURVE_COUNT_FEATURE_NAMES),
        "weights": parsed_weights,
        "intercept": intercept,
        "min_count": max(1, int(payload.get("min_count") or 1)),
        "max_count": max(1, int(payload.get("max_count") or 12)),
        "abstention_margin": float(payload.get("abstention_margin") or 0.0),
        "metadata": dict(payload.get("metadata") or {}),
    }
    return model, sha256_file(model_path), dict(payload)


def predict_curve_count(
    signals: Mapping[str, Any],
    model: Mapping[str, Any] | None,
) -> dict[str, Any]:
    if model is None:
        return {
            "prediction": int(signals["cv_count"]),
            "raw_prediction": float(signals["cv_count"]),
            "confidence": float(signals["cv_confidence"]),
            "abstained": False,
            "confidence_kind": "estimator_reported_non_calibrated",
        }
    vector = np.asarray(curve_count_feature_vector(signals), dtype=float)
    weights = np.asarray(model["weights"], dtype=float)
    raw_prediction = float(model.get("intercept") or 0.0) + float(np.dot(weights, vector))
    min_count = max(1, int(model.get("min_count") or 1))
    max_count = max(min_count, int(model.get("max_count") or 12))
    clipped = float(np.clip(raw_prediction, min_count, max_count))
    prediction = int(np.floor(clipped + 0.5))
    margin_confidence = float(np.clip(1.0 - 2.0 * abs(clipped - prediction), 0.0, 1.0))
    abstained = margin_confidence < float(model.get("abstention_margin") or 0.0)
    return {
        "prediction": None if abstained else prediction,
        "raw_prediction": raw_prediction,
        "confidence": margin_confidence,
        "abstained": abstained,
        "confidence_kind": "rounding_margin_non_calibrated",
    }


def summarize_curve_count_rows(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, float]:
    truth = [int(row["truth"]) for row in rows]
    predicted = [
        None if row.get("prediction") is None else int(row["prediction"])
        for row in rows
    ]
    confidences = [float(row.get("confidence") or 0.0) for row in rows]
    metrics = curve_count_metrics(truth, predicted, confidences=confidences)
    observed = [
        (int(row["truth"]), int(row["prediction"]))
        for row in rows
        if row.get("prediction") is not None
    ]
    metrics["coverage_rate"] = float(len(observed) / max(1, len(rows)))
    metrics["observed_exact_k_rate"] = float(
        sum(target == prediction for target, prediction in observed)
        / max(1, len(observed))
    )
    metrics["over_prediction_rate"] = float(
        sum(prediction > target for target, prediction in observed) / max(1, len(rows))
    )
    metrics["under_prediction_rate"] = float(
        sum(prediction < target for target, prediction in observed) / max(1, len(rows))
    )
    return {key: float(value) for key, value in metrics.items()}


def evaluate_curve_count(
    *,
    dataset_dir: str | Path,
    split: str = "holdout",
    model_path: str | Path | None = None,
    axis_checkpoint: str | Path | None = None,
    legend_checkpoint: str | Path | None = None,
    abstention_threshold: float | None = None,
    gpu_integrity: str = "not_checked",
    seed: int = 0,
    command: str = "",
    warm_repeat: bool = False,
    verify_dataset: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    view = load_governed_dataset(
        dataset_dir,
        "curve_count",
        splits=(split,),
        verify_dataset=verify_dataset,
    )
    normalized_split = next(iter(view.rows_by_split))
    model: dict[str, Any] | None = None
    model_sha256: str | None = None
    model_payload: dict[str, Any]
    if model_path is None:
        model_payload = {
            "model_id": "curve-count-cv-deterministic",
            "source": "cv_legend_long_span_hue",
        }
        model_tag = "cv-deterministic"
    else:
        model, model_sha256, model_payload = load_curve_count_model(model_path)
        model_tag = Path(model_path).stem

    rows: list[dict[str, Any]] = []
    latencies: list[float] = []
    warm_latencies: list[float] = []
    for raw_row in view.records(normalized_split):
        started = time.perf_counter()
        signals = extract_curve_count_signals(
            view.image_path(raw_row),
            axis_checkpoint=axis_checkpoint,
            legend_checkpoint=legend_checkpoint,
        )
        prediction = predict_curve_count(signals, model)
        threshold = (
            float(model.get("abstention_margin") or 0.0)
            if abstention_threshold is None and model is not None
            else float(abstention_threshold or 0.0)
        )
        final_prediction = prediction["prediction"]
        if final_prediction is not None and float(prediction["confidence"]) < threshold:
            final_prediction = None
            prediction["abstained"] = True
        truth = int(raw_row.get("annotation_curve_count") or 0)
        row = {
            "sample_id": str(raw_row["sample_id"]),
            "paper_id": str(raw_row.get("paper_id") or ""),
            "split": normalized_split,
            "truth": truth,
            "prediction": final_prediction,
            "raw_prediction": prediction["raw_prediction"],
            "confidence": prediction["confidence"],
            "confidence_kind": prediction["confidence_kind"],
            "abstained": bool(prediction["abstained"]),
            "abs_error": (
                abs(truth - int(final_prediction))
                if final_prediction is not None
                else None
            ),
            "cv_count": signals["cv_count"],
            "cv_confidence": signals["cv_confidence"],
            "source": signals["source"],
            "plot_box": signals["plot_box"],
            "features": signals["features"],
            "difficulty_tags": list(raw_row.get("difficulty_tags") or []),
        }
        latency_ms = (time.perf_counter() - started) * 1000.0
        row["cold_latency_ms"] = latency_ms
        latencies.append(latency_ms)
        rows.append(row)
        if warm_repeat:
            # Curve signals are image-derived; the cached-predictor timing
            # excludes repeated model loading and image decoding.
            started_warm = time.perf_counter()
            predict_curve_count(signals, model)
            warm_latencies.append((time.perf_counter() - started_warm) * 1000.0)

    metrics = summarize_curve_count_rows(rows)
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        for tag in row.get("difficulty_tags") or []:
            buckets[str(tag)].append(row)
    hard_subsets = {"all": summarize_curve_count_rows(rows)}
    for tag, subset in sorted(buckets.items()):
        hard_subsets[tag] = {
            "samples": len(subset),
            **summarize_curve_count_rows(subset),
        }

    evaluation_split = EVALUATION_SPLIT_NAMES[normalized_split]
    hash_tag = model_sha256[:12] if model_sha256 else "deterministic"
    evaluation_id = (
        f"curve-count-{model_tag}-{hash_tag}-{view.dataset_id}-"
        f"{view.dataset_version}-{evaluation_split}-"
        f"{view.sample_manifest_sha256[:12]}"
    )
    latency = {
        "cold_p50": float(np.percentile(latencies, 50)) if latencies else None,
        "cold_p95": float(np.percentile(latencies, 95)) if latencies else None,
        "warm_p50": float(np.percentile(warm_latencies, 50)) if warm_latencies else None,
        "warm_p95": float(np.percentile(warm_latencies, 95)) if warm_latencies else None,
    }
    report = {
        "schema_version": "materials-agent/evaluation-report/v1",
        "evaluation_id": evaluation_id,
        "dataset": {
            "id": view.dataset_id,
            "version": view.dataset_version,
            "split": evaluation_split,
            "locked": evaluation_split == "holdout",
            "tuning_allowed": evaluation_split != "holdout",
            "manifest_sha256": view.sample_manifest_sha256,
            "dataset_digest": view.dataset_digest,
            "usage_snapshot_digest": view.snapshot_digest,
            "counts": {
                "panels": len(rows),
                "curves": sum(int(row["truth"]) for row in rows),
                "papers": len({row["paper_id"] for row in rows if row["paper_id"]}),
            },
        },
        "settings": {
            "mode": "auto_k",
            "coordinate_space": "not_applicable",
            "scale": "not_applicable",
            "cache": "cold",
            "seeds": [int(seed)],
            "code_commit": "working-tree",
            "abstention_threshold": threshold,
            "oracle_k_role": "downstream_oracle_evaluation_only_not_count_accuracy",
            "model_source": str(Path(model_path).resolve()) if model_path else "curve_count_cv",
            "axis_checkpoint": str(axis_checkpoint) if axis_checkpoint else "configured_default",
            "legend_checkpoint": str(legend_checkpoint) if legend_checkpoint else "configured_default",
        },
        "tasks": {
            "curve_count": {
                "status": "evaluated",
                "metrics": metrics,
                "hard_subsets": hard_subsets,
                "metric_note": (
                    "Auto-K predicts K from the image only. Oracle-K is used only "
                    "to isolate downstream curve matching and is not reported as "
                    "curve-count accuracy."
                ),
            }
        },
        "performance": {
            "gpu_integrity": gpu_integrity,
            "latency_ms": latency,
        },
        "provenance": {
            "command": command or "evaluate_curve_count",
            "generated_at": utc_now_iso(),
            "checkpoint_path": str(Path(model_path).resolve()) if model_path else None,
            "checkpoint_sha256": model_sha256,
            "model_config": model_payload,
            "dataset_usage_snapshot": view.snapshot(),
        },
    }
    return report, rows, view.snapshot()
