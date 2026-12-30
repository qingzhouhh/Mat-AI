#!/usr/bin/env python3
"""Train a governed Auto-K regressor using Train and Validation only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from matcurvs_patch.data_governance.contracts import (  # noqa: E402
    read_json,
    sha256_file,
    write_json,
    write_jsonl,
)
from matcurvs_patch.model_optimization.contracts import ModelOptimizationError  # noqa: E402
from matcurvs_patch.model_optimization.curve_count import (  # noqa: E402
    evaluate_curve_count,
    extract_curve_count_signals,
    predict_curve_count,
    summarize_curve_count_rows,
    utc_now_iso,
)
from matcurvs_patch.model_optimization.curve_count_training import (  # noqa: E402
    curve_count_selection_key,
    fit_curve_count_regressor,
    validate_curve_count_training_config,
)
from matcurvs_patch.model_optimization.dataset import load_governed_dataset  # noqa: E402


def _signal_rows(
    view: Any,
    split: str,
    *,
    axis_checkpoint: Path | None,
    legend_checkpoint: Path | None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for raw_row in view.records(split):
        signals = extract_curve_count_signals(
            view.image_path(raw_row),
            axis_checkpoint=axis_checkpoint,
            legend_checkpoint=legend_checkpoint,
        )
        rows.append({
            "sample_id": str(raw_row["sample_id"]),
            "paper_id": str(raw_row.get("paper_id") or ""),
            "split": split,
            "truth": int(raw_row.get("annotation_curve_count") or 0),
            "difficulty_tags": list(raw_row.get("difficulty_tags") or []),
            "cv_count": signals["cv_count"],
            "cv_confidence": signals["cv_confidence"],
            "source": signals["source"],
            "plot_box": signals["plot_box"],
            "features": signals["features"],
        })
    return rows


def _prediction_rows(
    signal_rows: list[dict[str, Any]],
    model: dict[str, Any] | None,
    *,
    abstention_threshold: float,
) -> list[dict[str, Any]]:
    predicted_rows: list[dict[str, Any]] = []
    for row in signal_rows:
        prediction = predict_curve_count(row, model)
        final_prediction = prediction["prediction"]
        if final_prediction is not None and prediction["confidence"] < abstention_threshold:
            final_prediction = None
        predicted_rows.append({
            "truth": int(row["truth"]),
            "prediction": final_prediction,
            "confidence": prediction["confidence"],
        })
    return predicted_rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--axis-checkpoint", type=Path)
    parser.add_argument("--legend-checkpoint", type=Path)
    parser.add_argument("--skip-dataset-validation", action="store_true")
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()
    command = shlex.join(sys.argv)

    try:
        config = validate_curve_count_training_config(read_json(args.config))
        dataset_config = config["dataset"]
        view = load_governed_dataset(
            args.dataset_dir,
            "curve_count",
            splits=("train", "val"),
            verify_dataset=not args.skip_dataset_validation,
        )
        if str(dataset_config.get("dataset_id") or "") != view.dataset_id:
            raise ModelOptimizationError(
                "curve_count_training_dataset_id_mismatch",
                "config dataset_id does not match the governed dataset",
            )
        if str(dataset_config.get("dataset_version") or "") != view.dataset_version:
            raise ModelOptimizationError(
                "curve_count_training_dataset_version_mismatch",
                "config dataset_version does not match the governed dataset",
            )

        train_rows = _signal_rows(
            view,
            "train",
            axis_checkpoint=args.axis_checkpoint,
            legend_checkpoint=args.legend_checkpoint,
        )
        val_rows = _signal_rows(
            view,
            "val",
            axis_checkpoint=args.axis_checkpoint,
            legend_checkpoint=args.legend_checkpoint,
        )
        training_config = config["training"]
        evaluation_config = config["evaluation"]
        deterministic_rows = _prediction_rows(val_rows, None, abstention_threshold=0.0)
        deterministic_metrics = summarize_curve_count_rows(deterministic_rows)

        candidates: list[dict[str, Any]] = []
        fitted_models: dict[float, dict[str, Any]] = {}
        for raw_alpha in training_config["alpha_grid"]:
            alpha = float(raw_alpha)
            candidate_model = fit_curve_count_regressor(
                train_rows,
                alpha=alpha,
                min_count=int(training_config.get("min_count", 1)),
                max_count=int(training_config.get("max_count", 8)),
            )
            predicted_rows = _prediction_rows(
                val_rows,
                candidate_model,
                abstention_threshold=0.0,
            )
            metrics = summarize_curve_count_rows(predicted_rows)
            candidates.append({
                "alpha": alpha,
                "selection_key": list(curve_count_selection_key(metrics)),
                "metrics": metrics,
            })
            fitted_models[alpha] = candidate_model

        selected = max(candidates, key=lambda item: tuple(item["selection_key"]))
        selected_alpha = float(selected["alpha"])
        model_payload = fitted_models[selected_alpha]
        abstention_margin = float(evaluation_config.get("abstention_margin", 0.0))
        model_payload["abstention_margin"] = abstention_margin
        created_at = utc_now_iso()
        model_payload["metadata"].update({
            "model_id": config["model_id"],
            "created_at": created_at,
            "training_command": command,
            "training_script": "scripts/train_curve_count.py",
            "dataset_id": view.dataset_id,
            "dataset_version": view.dataset_version,
            "dataset_digest": view.dataset_digest,
            "sample_manifest_sha256": view.sample_manifest_sha256,
            "dataset_usage_snapshot_digest": view.snapshot_digest,
            "fit_split": "train",
            "selection_split": "val",
            "holdout_used_for_training": False,
            "holdout_used_for_selection": False,
            "selected_alpha": selected_alpha,
            "selection_primary_metric": "exact_k_rate",
            "validation_metrics": selected["metrics"],
            "input_dependency": "axisLine.pt + legend.pt + deterministic trace signals",
            "governance_limit": (
                "Axis and legend checkpoints are input dependencies here; their "
                "own detection accuracy is evaluated separately."
            ),
        })

        args.output_dir.mkdir(parents=True, exist_ok=True)
        model_path = args.output_dir / "curve_count_model.json"
        train_features_path = args.output_dir / "train_signals.jsonl"
        val_features_path = args.output_dir / "validation_signals.jsonl"
        validation_report_path = args.output_dir / "validation_report.json"
        snapshot_path = args.output_dir / "dataset_usage_snapshot.json"
        training_run_path = args.output_dir / "training_run.json"
        write_json(model_path, model_payload)
        write_jsonl(train_features_path, train_rows)
        write_jsonl(val_features_path, val_rows)
        write_json(snapshot_path, view.snapshot())

        abstention_sweep: list[dict[str, Any]] = []
        for raw_threshold in evaluation_config.get("abstention_sweep") or [0.0]:
            threshold = float(raw_threshold)
            metrics = summarize_curve_count_rows(
                _prediction_rows(
                    val_rows,
                    model_payload,
                    abstention_threshold=threshold,
                )
            )
            abstention_sweep.append({
                "threshold": threshold,
                "metrics": metrics,
            })

        validation_report, _, _ = evaluate_curve_count(
            dataset_dir=args.dataset_dir,
            split="val",
            model_path=model_path,
            axis_checkpoint=args.axis_checkpoint,
            legend_checkpoint=args.legend_checkpoint,
            seed=0,
            command=f"{command} && evaluate_curve_count --split val",
            warm_repeat=bool(evaluation_config.get("warm_repeat", False)),
            verify_dataset=not args.skip_dataset_validation,
        )
        write_json(validation_report_path, validation_report)
        training_run = {
            "schema_version": "mat-ai/curve-count-training-run/v1",
            "model_id": config["model_id"],
            "created_at": created_at,
            "training_command": command,
            "training_script": "scripts/train_curve_count.py",
            "config_path": str(args.config.resolve()),
            "config": config,
            "dataset": {
                "id": view.dataset_id,
                "version": view.dataset_version,
                "digest": view.dataset_digest,
                "manifest_sha256": view.sample_manifest_sha256,
                "usage_snapshot_digest": view.snapshot_digest,
                "fit_split": "train",
                "selection_split": "val",
                "holdout_used": False,
            },
            "training_panels": len(train_rows),
            "validation_panels": len(val_rows),
            "candidates": candidates,
            "selected_alpha": selected_alpha,
            "abstention_margin": abstention_margin,
            "validation_abstention_sweep": abstention_sweep,
            "deterministic_validation_metrics": deterministic_metrics,
            "selected_validation_metrics": selected["metrics"],
            "model_path": str(model_path.resolve()),
            "model_sha256": sha256_file(model_path),
            "validation_report_path": str(validation_report_path.resolve()),
        }
        write_json(training_run_path, training_run)
    except (OSError, ValueError, ModelOptimizationError) as exc:
        code = getattr(exc, "code", "curve_count_training_failed")
        payload = {"ok": False, "error": {"code": code, "message": str(exc)}}
        if args.as_json:
            print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        else:
            print(f"ERROR {code}: {exc}", file=sys.stderr)
        return 2

    payload = {
        "ok": True,
        "model_id": config["model_id"],
        "selected_alpha": selected_alpha,
        "model_path": str(model_path),
        "model_sha256": training_run["model_sha256"],
        "training_panels": len(train_rows),
        "validation_metrics": selected["metrics"],
        "validation_report": str(validation_report_path),
        "usage_snapshot_digest": view.snapshot_digest,
    }
    if args.as_json:
        print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print(
            f"wrote {model_path} | alpha={selected_alpha:g} | "
            f"val exact={selected['metrics']['exact_k_rate']:.4f} "
            f"MAE={selected['metrics']['mean_abs_error']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
