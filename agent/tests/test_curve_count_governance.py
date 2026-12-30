from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from matcurvs_patch.data_governance.contracts import write_json
from matcurvs_patch.model_optimization.curve_count import (
    CURVE_COUNT_FEATURE_NAMES,
    extract_curve_count_signals,
    load_curve_count_model,
    predict_curve_count,
    summarize_curve_count_rows,
)
from matcurvs_patch.model_optimization.curve_count_training import (
    fit_curve_count_regressor,
    validate_curve_count_training_config,
)


def _image(tmp_path: Path) -> Path:
    path = tmp_path / "plot.png"
    image = np.full((120, 220, 3), 255, dtype=np.uint8)
    cv2.line(image, (20, 30), (200, 80), (40, 40, 220), 2)
    cv2.imwrite(str(path), image)
    return path


def _raw_estimate() -> dict:
    return {
        "curve_count": 3,
        "confidence": 0.7,
        "plot_box": [10, 10, 210, 110],
        "legend": {"count": 2, "boxes": 1, "rows": 4},
        "trace": {
            "long_span": 3,
            "color_clusters": 2,
            "long_components": [
                {"width": 100, "height": 15, "area": 1200},
                {"width": 80, "height": 12, "area": 900},
            ],
        },
        "source": "cv_legend_long_span_hue",
    }


def test_signal_extraction_builds_stable_feature_contract(
    tmp_path: Path,
    monkeypatch,
) -> None:
    image_path = _image(tmp_path)
    monkeypatch.setattr(
        "matcurvs_patch.curve_count_cv.estimate_curve_count",
        lambda *_args, **_kwargs: _raw_estimate(),
    )
    signals = extract_curve_count_signals(image_path)
    assert list(signals["features"]) == list(CURVE_COUNT_FEATURE_NAMES)
    assert signals["cv_count"] == 3
    assert signals["features"]["legend_count"] == 2.0
    assert signals["features"]["long_span"] == 3.0
    assert signals["features"]["max_long_width_ratio"] == 0.5


def test_deterministic_prediction_keeps_auto_k_separate_from_truth() -> None:
    signals = {
        "cv_count": 3,
        "cv_confidence": 0.7,
        "features": {name: 0.0 for name in CURVE_COUNT_FEATURE_NAMES},
    }
    prediction = predict_curve_count(signals, None)
    assert prediction["prediction"] == 3
    assert prediction["confidence_kind"] == "estimator_reported_non_calibrated"


def test_ridge_model_rounds_clips_and_abstains_by_margin(tmp_path: Path) -> None:
    rows = []
    for index in range(10):
        truth = 1 + index % 4
        features = {
            "cv_count": float(truth),
            "cv_confidence": 0.8,
            "legend_count": float(truth),
            "legend_boxes": 1.0,
            "legend_rows": float(truth * 2),
            "long_span": float(truth),
            "color_clusters": float(truth),
            "long_component_count": float(truth),
            "max_long_width_ratio": 0.6,
            "plot_aspect": 2.0,
            "image_aspect": 1.8,
            "has_legend": 1.0,
            "legend_trace_gap": 0.0,
            "color_cluster_ratio": 1.0,
        }
        rows.append({"truth": truth, "features": features})
    model = fit_curve_count_regressor(rows, alpha=0.1, max_count=8)
    model["abstention_margin"] = 1.01
    path = tmp_path / "curve_count_model.json"
    write_json(path, model)
    loaded, digest, _ = load_curve_count_model(path)
    assert len(digest) == 64
    prediction = predict_curve_count(rows[0], loaded)
    assert prediction["prediction"] is None
    assert prediction["abstained"] is True
    assert 1 <= prediction["raw_prediction"] <= 12


def test_curve_count_metrics_separate_abstention_and_observations() -> None:
    metrics = summarize_curve_count_rows([
        {"truth": 2, "prediction": 2, "confidence": 0.9},
        {"truth": 3, "prediction": 2, "confidence": 0.4},
        {"truth": 4, "prediction": None, "confidence": 0.1},
        {"truth": 1, "prediction": 1, "confidence": 0.8},
    ])
    assert metrics["exact_k_rate"] == 0.5
    assert metrics["abstention_rate"] == 0.25
    assert metrics["coverage_rate"] == 0.75
    assert metrics["observed_exact_k_rate"] == 2 / 3
    assert metrics["over_prediction_rate"] == 0.0
    assert metrics["under_prediction_rate"] == 0.25


def test_curve_count_training_config_keeps_holdout_final_only() -> None:
    config = json.loads(
        (Path(__file__).resolve().parents[2] / "configs/model_optimization/curve_count_candidate_v1.json")
        .read_text(encoding="utf-8")
    )
    assert validate_curve_count_training_config(config)["dataset"]["fit_split"] == "train"
    bad = dict(config)
    bad["dataset"] = {**config["dataset"], "holdout_role": "validation"}
    try:
        validate_curve_count_training_config(bad)
    except ValueError as exc:
        assert getattr(exc, "code", "") == "curve_count_training_holdout_policy_invalid"
    else:  # pragma: no cover
        raise AssertionError("Holdout reuse must be rejected")
