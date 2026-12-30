#!/usr/bin/env python3
"""Evaluate the round-2 short-horizontal-span candidate on Train/Validation.

This script reads already completed, cache-isolated baseline artifacts.  It
does not call the extraction pipeline, change production thresholds, mutate
models or touch the locked Holdout split.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mcp_servers.curve_tracking_utils import (  # noqa: E402
    short_span_curve_filter_applicable,
)
from matcurvs_patch.data_governance.contracts import (  # noqa: E402
    read_jsonl,
    stable_sha256,
    write_json,
)
from matcurvs_patch.model_optimization.contracts import (  # noqa: E402
    ModelOptimizationError,
)
from matcurvs_patch.model_optimization.dataset import (  # noqa: E402
    load_governed_dataset,
)
from matcurvs_patch.model_optimization.round2_validation import (  # noqa: E402
    ROUND2_SPAN_FILTER_GRID,
    ROUND2_SPAN_FILTER_THRESHOLD,
    classify_count_error,
    filter_short_span_curves,
    normalized_axis_annotation,
    normalized_ground_truth_points,
    utc_now_iso,
)


SCHEMA = "mat-ai/matcurvs-round2-span-candidate/v1"
EVALUATOR = ROOT / "scripts" / "evaluate_agent_hybrid_hold90.py"


def _load_evaluator() -> Any:
    spec = importlib.util.spec_from_file_location(
        "matcurvs_round2_span_evaluator",
        EVALUATOR,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load Hold90 evaluator helpers")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _parse_plot_width(
    raw_area: Any,
    *,
    image_width: int,
    image_height: int,
) -> float | None:
    if isinstance(raw_area, Mapping):
        raw_area = raw_area.get("plot_area")
    if not isinstance(raw_area, (list, tuple)) or len(raw_area) < 4:
        return None
    try:
        x0, y0, x1, y1 = (float(value) for value in raw_area[:4])
    except (TypeError, ValueError):
        return None
    if not all(np.isfinite(value) for value in (x0, y0, x1, y1)):
        return None
    if max(abs(x0), abs(y0), abs(x1), abs(y1)) <= 1.5:
        x0 *= image_width
        x1 *= image_width
        y0 *= image_height
        y1 *= image_height
    if x1 <= x0 or y1 <= y0:
        return None
    if x0 < -2 or y0 < -2 or x1 > image_width + 2 or y1 > image_height + 2:
        return None
    return float(x1 - x0)


def _extraction_plot_width(
    extraction: Mapping[str, Any],
    *,
    image_width: int,
    image_height: int,
) -> float:
    calibration = (
        extraction.get("calibration")
        if isinstance(extraction.get("calibration"), Mapping)
        else {}
    )
    diagnostics = (
        calibration.get("diagnostics")
        if isinstance(calibration.get("diagnostics"), Mapping)
        else {}
    )
    cal_axis = (
        calibration.get("axis_detection")
        if isinstance(calibration.get("axis_detection"), Mapping)
        else {}
    )
    result_axis = (
        extraction.get("axis_detection")
        if isinstance(extraction.get("axis_detection"), Mapping)
        else {}
    )
    candidates = (
        result_axis.get("plot_area"),
        extraction.get("plot_area"),
        cal_axis.get("plot_area"),
        calibration.get("plot_area"),
        (diagnostics.get("x") or {}).get("plot_area")
        if isinstance(diagnostics.get("x"), Mapping)
        else None,
    )
    for candidate in candidates:
        width = _parse_plot_width(
            candidate,
            image_width=image_width,
            image_height=image_height,
        )
        if width is not None:
            return width
    return float(max(1, image_width))


def _find_extraction(
    baseline_dir: Path,
    *,
    split: str,
    record: Mapping[str, Any],
) -> Path:
    run_id = str(record.get("run_id") or "")
    sample_id = str(record.get("sample_id") or "")
    if not run_id or not sample_id:
        raise ValueError("baseline record is missing run_id or sample_id")
    digest = hashlib.sha1(sample_id.encode("utf-8")).hexdigest()[:10]
    output_id = f"round2_{run_id}_{digest}"
    run_root = baseline_dir / "isolated_outputs" / split / run_id
    matches = list(run_root.glob(f"{output_id}_*/*/extraction.json"))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"expected one extraction artifact for {sample_id}, found {len(matches)}"
        )
    return matches[0]


def _load_baseline_items(
    baseline_dir: Path,
    *,
    split: str,
    view: Any,
    evaluator: Any,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, int]]:
    report_path = baseline_dir / f"round2_{split}_baseline.json"
    manifest_path = baseline_dir / f"round2_{split}_batch_manifest.json"
    samples_path = baseline_dir / f"round2_{split}_samples.jsonl"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = read_jsonl(samples_path)
    governed = {
        str(row["sample_id"]): dict(row)
        for row in view.records(split)
    }
    fold_by_sample = {
        str(panel["sample_id"]): int(panel["cv_fold"])
        for panel in manifest.get("panels") or []
        if panel.get("cv_fold") is not None
    }
    items: list[dict[str, Any]] = []
    for record in records:
        sample_id = str(record["sample_id"])
        row = governed.get(sample_id)
        if row is None:
            raise ValueError(f"governed row missing for {sample_id}")
        image_path = view.image_path(row)
        annotation_path = view.normalized_annotation_path(row)
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"cannot decode governed image for {sample_id}")
        shape = (int(image.shape[0]), int(image.shape[1]))
        annotation = json.loads(annotation_path.read_text(encoding="utf-8"))
        gt_points = normalized_ground_truth_points(annotation)
        if len(gt_points) != int(record.get("n_gt") or 0):
            raise ValueError(f"ground-truth count mismatch for {sample_id}")
        extraction_path = _find_extraction(
            baseline_dir,
            split=split,
            record=record,
        )
        extraction = json.loads(extraction_path.read_text(encoding="utf-8"))
        raw_curves = [
            curve for curve in extraction.get("curves") or []
            if isinstance(curve, Mapping)
        ]
        valid_curves = [
            curve for curve in raw_curves
            if len(evaluator._prediction_points({"curves": [curve]})) == 1
        ]
        if len(valid_curves) != int(record.get("n_pred") or 0):
            raise ValueError(f"prediction count mismatch for {sample_id}")
        items.append({
            "sample_id": sample_id,
            "split": split,
            "fold": fold_by_sample.get(sample_id),
            "n_gt": len(gt_points),
            "baseline_n_pred": len(valid_curves),
            "shape": shape,
            "gt_points": gt_points,
            "gt_masks": [evaluator._rasterize(points, shape) for points in gt_points],
            "annotation": annotation,
            "extraction": extraction,
            "curves": valid_curves,
            "figure_kind": str(
                (
                    extraction.get("semantic_context")
                    if isinstance(extraction.get("semantic_context"), Mapping)
                    else {}
                ).get("figure_kind")
                or ""
            ),
            "plot_width": _extraction_plot_width(
                extraction,
                image_width=shape[1],
                image_height=shape[0],
            ),
            "baseline_record": record,
        })
    return items, report, fold_by_sample


def _evaluate_items(
    items: Sequence[Mapping[str, Any]],
    *,
    threshold: float,
    evaluator: Any,
) -> dict[str, Any]:
    panel_rows: list[dict[str, Any]] = []
    for item in items:
        rule_applicable = short_span_curve_filter_applicable(
            str(item.get("figure_kind") or "")
        )
        if threshold > 0.0 and rule_applicable:
            filtered = filter_short_span_curves(
                item["curves"],
                plot_width=float(item["plot_width"]),
                min_span_fraction=threshold,
            )
            kept_curves = filtered["curves"]
            rejected = filtered["rejected"]
        else:
            kept_curves = list(item["curves"])
            rejected = []
        result = {**item["extraction"], "curves": kept_curves}
        pred_points = evaluator._prediction_points(result)
        pred_masks = [
            evaluator._rasterize(points, item["shape"])
            for points in pred_points
        ]
        ious, mean_iou = evaluator._match(item["gt_masks"], pred_masks)
        matched_counts = {
            key: sum(float(value) >= cut for value in ious)
            for key, cut in (("lr05", 0.5), ("lr06", 0.6), ("lr07", 0.7))
        }
        n_gt = int(item["n_gt"])
        n_pred = len(pred_points)
        range_aligned = evaluator._range_aligned_evaluation(
            item["gt_points"],
            pred_points,
            normalized_axis_annotation(item["annotation"]),
            result,
            item["shape"],
        )
        panel_rows.append({
            "sample_id": str(item["sample_id"]),
            "fold": item.get("fold"),
            "n_gt": n_gt,
            "n_pred": n_pred,
            "baseline_n_pred": int(item["baseline_n_pred"]),
            "direction": classify_count_error(n_gt, n_pred),
            "abs_error": abs(n_gt - n_pred),
            "matched_counts": matched_counts,
            "panel_lr": {
                "lr05": matched_counts["lr05"] / n_gt if n_gt else 0.0,
                "lr06": matched_counts["lr06"] / n_gt if n_gt else 0.0,
                "lr07": matched_counts["lr07"] / n_gt if n_gt else 0.0,
            },
            "mean_matched_iou": float(mean_iou),
            "range_aligned": range_aligned,
            "removed_curve_count": len(rejected),
            "figure_kind": str(item.get("figure_kind") or ""),
            "span_filter_applicable": rule_applicable,
            "rejected": rejected,
        })

    total = len(panel_rows)
    if total == 0:
        raise ValueError("cannot evaluate an empty panel set")
    gt_total = sum(row["n_gt"] for row in panel_rows)
    matched_totals = {
        key: sum(int(row["matched_counts"][key]) for row in panel_rows)
        for key in ("lr05", "lr06", "lr07")
    }
    range_matched_totals = {
        key: sum(
            int(row["range_aligned"]["range_aligned_matched_counts"][key])
            for row in panel_rows
        )
        for key in ("lr05", "lr06", "lr07")
    }
    zero = partial = full = 0
    for row in panel_rows:
        recovered = int(row["matched_counts"]["lr05"])
        if recovered == 0:
            zero += 1
        elif recovered < int(row["n_gt"]):
            partial += 1
        else:
            full += 1
    baseline_exact = sum(
        int(row["baseline_n_pred"]) == int(row["n_gt"])
        for row in panel_rows
    )
    filtered_exact = sum(row["direction"] == "exact" for row in panel_rows)
    changed = [
        row for row in panel_rows
        if int(row["n_pred"]) != int(row["baseline_n_pred"])
    ]
    fixes = sum(
        int(row["baseline_n_pred"]) != int(row["n_gt"])
        and int(row["n_pred"]) == int(row["n_gt"])
        for row in changed
    )
    regressions = sum(
        int(row["baseline_n_pred"]) == int(row["n_gt"])
        and int(row["n_pred"]) != int(row["n_gt"])
        for row in changed
    )
    return {
        "panels": total,
        "curves_gt": gt_total,
        "exact_k_rate": round(filtered_exact / total, 6),
        "mean_abs_error": round(
            sum(row["abs_error"] for row in panel_rows) / total,
            6,
        ),
        "within_1_rate": round(
            sum(row["abs_error"] <= 1 for row in panel_rows) / total,
            6,
        ),
        "over_prediction_rate": round(
            sum(row["direction"] == "over" for row in panel_rows) / total,
            6,
        ),
        "under_prediction_rate": round(
            sum(row["direction"] == "under" for row in panel_rows) / total,
            6,
        ),
        "panel_lr05": round(
            float(np.mean([row["panel_lr"]["lr05"] for row in panel_rows])),
            6,
        ),
        "panel_lr06": round(
            float(np.mean([row["panel_lr"]["lr06"] for row in panel_rows])),
            6,
        ),
        "panel_lr07": round(
            float(np.mean([row["panel_lr"]["lr07"] for row in panel_rows])),
            6,
        ),
        "curve_weighted_lr05": round(
            matched_totals["lr05"] / gt_total if gt_total else 0.0,
            6,
        ),
        "curve_weighted_lr06": round(
            matched_totals["lr06"] / gt_total if gt_total else 0.0,
            6,
        ),
        "curve_weighted_lr07": round(
            matched_totals["lr07"] / gt_total if gt_total else 0.0,
            6,
        ),
        "mean_matched_iou": round(
            float(np.mean([row["mean_matched_iou"] for row in panel_rows])),
            6,
        ),
        "range_aligned_panel_lr05": round(
            float(np.mean([
                row["range_aligned"]["range_aligned_lr05"]
                for row in panel_rows
            ])),
            6,
        ),
        "range_aligned_panel_lr06": round(
            float(np.mean([
                row["range_aligned"]["range_aligned_lr06"]
                for row in panel_rows
            ])),
            6,
        ),
        "range_aligned_panel_lr07": round(
            float(np.mean([
                row["range_aligned"]["range_aligned_lr07"]
                for row in panel_rows
            ])),
            6,
        ),
        "range_aligned_curve_weighted_lr05": round(
            range_matched_totals["lr05"] / gt_total if gt_total else 0.0,
            6,
        ),
        "range_aligned_mean_matched_iou": round(
            float(np.mean([
                row["range_aligned"]["range_aligned_mean_matched_iou"]
                for row in panel_rows
            ])),
            6,
        ),
        "zero_match_panels": zero,
        "partial_match_panels": partial,
        "full_match_panels": full,
        "changed_panels": len(changed),
        "removed_curves": sum(row["removed_curve_count"] for row in panel_rows),
        "fixes": fixes,
        "regressions": regressions,
        "exact_panel_delta": filtered_exact - baseline_exact,
        "changed_panel_ids": [
            row["sample_id"]
            for row in changed
        ],
    }


def _assert_baseline_matches(
    *,
    split: str,
    recomputed: Mapping[str, Any],
    reported: Mapping[str, Any],
) -> dict[str, Any]:
    pairs = (
        ("exact_k_rate", "exact_k_rate"),
        ("mean_abs_error", "mean_abs_error"),
        ("over_prediction_rate", "over_prediction_rate"),
        ("under_prediction_rate", "under_prediction_rate"),
        ("panel_lr05", "panel_lr05"),
        ("panel_lr06", "panel_lr06"),
        ("panel_lr07", "panel_lr07"),
        ("curve_weighted_lr05", "curve_weighted_lr05"),
        ("curve_weighted_lr06", "curve_weighted_lr06"),
        ("curve_weighted_lr07", "curve_weighted_lr07"),
        ("mean_matched_iou", "mean_matched_iou"),
    )
    deltas: dict[str, float] = {}
    for recomputed_key, reported_key in pairs:
        left = float(recomputed[recomputed_key])
        right = float(reported[reported_key])
        delta = abs(left - right)
        deltas[recomputed_key] = delta
        if delta > 1e-5:
            raise ValueError(
                f"{split} baseline mismatch for {recomputed_key}: "
                f"{left} != {right}"
            )
    return deltas


def _fold_results(
    items: Sequence[Mapping[str, Any]],
    *,
    threshold: float,
    evaluator: Any,
) -> list[dict[str, Any]]:
    grouped: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for item in items:
        fold = item.get("fold")
        if fold is not None:
            grouped[int(fold)].append(item)
    result = []
    for fold, fold_items in sorted(grouped.items()):
        baseline = _evaluate_items(
            fold_items,
            threshold=0.0,
            evaluator=evaluator,
        )
        candidate = _evaluate_items(
            fold_items,
            threshold=threshold,
            evaluator=evaluator,
        )
        result.append({
            "cv_fold": fold,
            "panels": int(candidate["panels"]),
            "baseline": baseline,
            "candidate": candidate,
            "deltas": {
                "exact_k_rate": round(
                    candidate["exact_k_rate"] - baseline["exact_k_rate"],
                    6,
                ),
                "mean_abs_error": round(
                    candidate["mean_abs_error"] - baseline["mean_abs_error"],
                    6,
                ),
                "over_prediction_rate": round(
                    candidate["over_prediction_rate"]
                    - baseline["over_prediction_rate"],
                    6,
                ),
                "panel_lr05": round(
                    candidate["panel_lr05"] - baseline["panel_lr05"],
                    6,
                ),
            },
        })
    return result


def _parse_thresholds(raw: str, candidate: float) -> list[float]:
    parsed: set[float] = {float(candidate)}
    for value in str(raw or "").split(","):
        value = value.strip()
        if not value:
            continue
        threshold = float(value)
        if not np.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
            raise ValueError("thresholds must be finite values between 0 and 1")
        parsed.add(threshold)
    return sorted(parsed)


def run_evaluation(
    *,
    dataset_dir: Path,
    train_baseline_dir: Path,
    val_baseline_dir: Path,
    output_path: Path,
    candidate_threshold: float,
    thresholds: Sequence[float],
) -> dict[str, Any]:
    if not np.isfinite(candidate_threshold) or not 0.0 <= candidate_threshold <= 1.0:
        raise ValueError("candidate threshold must be between 0 and 1")
    view = load_governed_dataset(
        dataset_dir,
        "curve_count",
        splits=("train", "val"),
        verify_dataset=True,
    )
    evaluator = _load_evaluator()
    train_items, train_report, _ = _load_baseline_items(
        train_baseline_dir,
        split="train",
        view=view,
        evaluator=evaluator,
    )
    val_items, val_report, _ = _load_baseline_items(
        val_baseline_dir,
        split="val",
        view=view,
        evaluator=evaluator,
    )
    train_baseline = _evaluate_items(
        train_items,
        threshold=0.0,
        evaluator=evaluator,
    )
    val_baseline = _evaluate_items(
        val_items,
        threshold=0.0,
        evaluator=evaluator,
    )
    train_deltas = _assert_baseline_matches(
        split="train",
        recomputed=train_baseline,
        reported=train_report["metrics"],
    )
    val_deltas = _assert_baseline_matches(
        split="val",
        recomputed=val_baseline,
        reported=val_report["metrics"],
    )

    threshold_results = []
    for threshold in thresholds:
        train_metrics = _evaluate_items(
            train_items,
            threshold=threshold,
            evaluator=evaluator,
        )
        val_metrics = _evaluate_items(
            val_items,
            threshold=threshold,
            evaluator=evaluator,
        )
        threshold_results.append({
            "threshold": threshold,
            "train": train_metrics,
            "validation": val_metrics,
        })
    candidate_result = next(
        item for item in threshold_results
        if abs(float(item["threshold"]) - float(candidate_threshold)) < 1e-12
    )
    candidate_train_folds = _fold_results(
        train_items,
        threshold=candidate_threshold,
        evaluator=evaluator,
    )
    candidate = {
        "threshold": float(candidate_threshold),
        "production_applied": False,
        "holdout_used": False,
        "train": candidate_result["train"],
        "validation": candidate_result["validation"],
        "train_grouped_cv_folds": candidate_train_folds,
    }
    report = {
        "schema_version": SCHEMA,
        "created_at": utc_now_iso(),
        "experimental_only": True,
        "production_applied": False,
        "models_modified": False,
        "services_modified": False,
        "holdout_used": False,
        "dataset": {
            "id": view.dataset_id,
            "version": view.dataset_version,
            "digest": view.dataset_digest,
            "view_counts": {
                "train": len(train_items),
                "validation": len(val_items),
            },
            "excluded_counts": {
                "train": len([
                    item for item in view.exclusions
                    if item.get("split") == "train"
                ]),
                "validation": len([
                    item for item in view.exclusions
                    if item.get("split") == "val"
                ]),
            },
        },
        "protocol": {
            "candidate": "drop curves spanning less than a fixed fraction of plot width",
            "candidate_threshold_rationale": (
                "lower boundary of the stable 0.45-0.50 Train grouped-CV "
                "plateau, chosen to limit deletion of partial true curves"
            ),
            "minimum_kept_curves": 1,
            "unknown_geometry_policy": "preserve",
            "train_selection": "grouped 5-fold by paper_id; no Holdout",
            "validation_role": "independent confirmation after Train-only selection",
            "coordinate_space": "native image pixels",
            "range_aligned_reported_separately": True,
        },
        "baseline": {
            "train": train_baseline,
            "validation": val_baseline,
            "recomputed_train_delta": train_deltas,
            "recomputed_validation_delta": val_deltas,
        },
        "threshold_results": threshold_results,
        "candidate": candidate,
        "limitations": [
            "The filter operates after trajectory extraction and can reduce over-counting without reconstructing a missing curve.",
            "The current cell/curve benchmark annotations cover nearly the full plot width; local partial curves in other domains may need a separate route.",
            "Panel LR and IoU do not establish physical-axis correctness or identify material phases.",
            "This report is an offline candidate evaluation and does not change production behavior.",
        ],
        "records_digest": stable_sha256({
            "train": candidate_result["train"]["changed_panel_ids"],
            "validation": candidate_result["validation"]["changed_panel_ids"],
        }),
    }
    write_json(output_path, report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=ROOT / "data/governance/matcurvs_l1_stage4_v1",
    )
    parser.add_argument("--train-baseline-dir", type=Path, required=True)
    parser.add_argument("--val-baseline-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--candidate-threshold",
        type=float,
        default=ROUND2_SPAN_FILTER_THRESHOLD,
    )
    parser.add_argument(
        "--thresholds",
        default=",".join(str(value) for value in ROUND2_SPAN_FILTER_GRID),
    )
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()
    try:
        thresholds = _parse_thresholds(
            args.thresholds,
            args.candidate_threshold,
        )
        report = run_evaluation(
            dataset_dir=args.dataset_dir.resolve(),
            train_baseline_dir=args.train_baseline_dir.resolve(),
            val_baseline_dir=args.val_baseline_dir.resolve(),
            output_path=args.output.resolve(),
            candidate_threshold=float(args.candidate_threshold),
            thresholds=thresholds,
        )
    except (OSError, ValueError, ModelOptimizationError) as exc:
        print(
            json.dumps(
                {
                    "ok": False,
                    "error": {
                        "code": getattr(exc, "code", "round2_span_filter_failed"),
                        "message": str(exc),
                    },
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 2
    if args.as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        candidate = report["candidate"]
        train = candidate["train"]
        val = candidate["validation"]
        print(
            f"span candidate threshold={candidate['threshold']:.2f} | "
            f"train exact={train['exact_k_rate']:.4f} MAE={train['mean_abs_error']:.4f} | "
            f"val exact={val['exact_k_rate']:.4f} MAE={val['mean_abs_error']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
