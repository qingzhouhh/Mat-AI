#!/usr/bin/env python3
"""Train a governed curve-connection scorer using Train and Validation only."""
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
from matcurvs_patch.model_optimization.dataset import load_governed_dataset  # noqa: E402
from matcurvs_patch.model_optimization.tracking import (  # noqa: E402
    build_tracking_samples,
    evaluate_curve_tracking,
    evaluate_tracking,
    utc_now_iso,
)
from matcurvs_patch.model_optimization.tracking_training import (  # noqa: E402
    fit_connection_scorer_model,
    tracking_selection_key,
    validate_tracking_training_config,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--skip-dataset-validation", action="store_true")
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()
    command = shlex.join(sys.argv)

    try:
        config = validate_tracking_training_config(read_json(args.config))
        dataset_config = config["dataset"]
        view = load_governed_dataset(
            args.dataset_dir,
            "curve_tracking",
            splits=("train", "val"),
            verify_dataset=not args.skip_dataset_validation,
        )
        if str(dataset_config.get("dataset_id") or "") != view.dataset_id:
            raise ModelOptimizationError(
                "tracking_training_dataset_id_mismatch",
                f"config dataset {dataset_config.get('dataset_id')!r} != {view.dataset_id!r}",
            )
        if str(dataset_config.get("dataset_version") or "") != view.dataset_version:
            raise ModelOptimizationError(
                "tracking_training_dataset_version_mismatch",
                f"config version {dataset_config.get('dataset_version')!r} != {view.dataset_version!r}",
            )

        training_config = config["training"]
        sampling_config = config["sampling"]
        evaluation_config = config["evaluation"]
        training_rows = build_tracking_samples(
            view,
            split="train",
            negatives_per_positive=int(sampling_config.get("negatives_per_positive", 3)),
        )
        threshold = float(evaluation_config.get("threshold", 0.5))
        seed = int(training_config.get("seed", 42))
        weight_clip = float(training_config.get("weight_clip", 8.0))

        deterministic_metrics = evaluate_tracking(
            view,
            split="val",
            model=None,
            threshold=threshold,
            warm_repeat=bool(evaluation_config.get("warm_repeat", False)),
        )[0]
        candidates: list[dict[str, Any]] = []
        fitted_models: dict[float, dict[str, Any]] = {}
        for raw_c in training_config["c_grid"]:
            c_value = float(raw_c)
            model = fit_connection_scorer_model(
                training_rows,
                c_value=c_value,
                class_weight=training_config.get("class_weight", "balanced"),
                seed=seed,
                weight_clip=weight_clip,
            )
            metrics = evaluate_tracking(
                view,
                split="val",
                model=model,
                threshold=threshold,
                warm_repeat=False,
            )[0]
            candidates.append({
                "c_value": c_value,
                "selection_key": list(tracking_selection_key(metrics)),
                "metrics": metrics,
            })
            fitted_models[c_value] = model
        selected = max(
            candidates,
            key=lambda item: tuple(item["selection_key"]),
        )
        selected_c = float(selected["c_value"])
        model_payload = fitted_models[selected_c]
        created_at = utc_now_iso()
        model_payload["metadata"].update({
            "model_id": config["model_id"],
            "created_at": created_at,
            "training_command": command,
            "training_script": "scripts/train_connection_scorer.py",
            "dataset_id": view.dataset_id,
            "dataset_version": view.dataset_version,
            "dataset_digest": view.dataset_digest,
            "sample_manifest_sha256": view.sample_manifest_sha256,
            "dataset_usage_snapshot_digest": view.snapshot_digest,
            "fit_split": "train",
            "selection_split": "val",
            "holdout_used_for_training": False,
            "holdout_used_for_selection": False,
            "selected_c_value": selected_c,
            "selection_primary_metric": "curve_lr05",
            "validation_metrics": selected["metrics"],
            "available_supervision": {
                "trajectory_fragments": True,
                "explicit_occlusion_ranges": False,
                "explicit_break_ranges": False,
                "legend_semantics": False,
            },
            "feature_limitations": (
                "width and embedding features are not supervised by the governed "
                "L1 manifest and remain zero-valued in this candidate"
            ),
        })

        args.output_dir.mkdir(parents=True, exist_ok=True)
        model_path = args.output_dir / "connection_scorer.json"
        snapshot_path = args.output_dir / "dataset_usage_snapshot.json"
        pairs_path = args.output_dir / "training_pairs.jsonl"
        validation_report_path = args.output_dir / "validation_report.json"
        training_run_path = args.output_dir / "training_run.json"
        write_json(model_path, model_payload)
        write_json(snapshot_path, view.snapshot())
        write_jsonl(pairs_path, training_rows)

        validation_report, _, _, _ = evaluate_curve_tracking(
            dataset_dir=args.dataset_dir,
            split="val",
            model_path=model_path,
            threshold=threshold,
            seed=0,
            command=f"{command} && evaluate_curve_tracking --split val",
            warm_repeat=bool(evaluation_config.get("warm_repeat", False)),
            verify_dataset=not args.skip_dataset_validation,
        )
        write_json(validation_report_path, validation_report)
        training_run = {
            "schema_version": "mat-ai/tracking-training-run/v1",
            "model_id": config["model_id"],
            "created_at": created_at,
            "training_command": command,
            "training_script": "scripts/train_connection_scorer.py",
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
            "training_rows": len(training_rows),
            "training_classes": {
                "positive": sum(int(row["label"]) == 1 for row in training_rows),
                "negative": sum(int(row["label"]) == 0 for row in training_rows),
            },
            "candidates": candidates,
            "selected_c_value": selected_c,
            "deterministic_validation_metrics": deterministic_metrics,
            "selected_validation_metrics": selected["metrics"],
            "model_path": str(model_path.resolve()),
            "model_sha256": sha256_file(model_path),
            "validation_report_path": str(validation_report_path.resolve()),
        }
        write_json(training_run_path, training_run)
    except (OSError, ValueError, ModelOptimizationError) as exc:
        code = getattr(exc, "code", "connection_scorer_training_failed")
        payload = {"ok": False, "error": {"code": code, "message": str(exc)}}
        if args.as_json:
            print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        else:
            print(f"ERROR {code}: {exc}", file=sys.stderr)
        return 2

    payload = {
        "ok": True,
        "model_id": config["model_id"],
        "selected_c_value": selected_c,
        "model_path": str(model_path),
        "model_sha256": training_run["model_sha256"],
        "training_rows": len(training_rows),
        "validation_metrics": selected["metrics"],
        "validation_report": str(validation_report_path),
        "usage_snapshot_digest": view.snapshot_digest,
    }
    if args.as_json:
        print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print(
            f"wrote {model_path} | C={selected_c:g} | "
            f"val LR@0.5={selected['metrics']['curve_lr05']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
