#!/usr/bin/env python3
"""Run the controlled MatCurvs round-2 baseline on Train or Validation.

Every panel runs the production ``extract_curves`` entrypoint with its own
empty cache namespace and isolated output directory.  Holdout is rejected:
only Train and Validation are valid round-2 inputs.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
import uuid
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from matcurvs_patch.data_governance.contracts import (  # noqa: E402
    read_jsonl,
    sha256_file,
    stable_sha256,
    write_json,
    write_jsonl,
)
from matcurvs_patch.model_optimization.contracts import (  # noqa: E402
    ModelOptimizationError,
)
from matcurvs_patch.model_optimization.dataset import (  # noqa: E402
    load_governed_dataset,
)
from mcp_servers.curve_tracking_utils import EXPERIMENTAL_RULES  # noqa: E402
from matcurvs_patch.model_optimization.round2_validation import (  # noqa: E402
    ROUND2_BASELINE_SCHEMA,
    attribute_count_error,
    build_batch_manifest,
    build_breakdowns,
    classify_count_error,
    count_evidence_map,
    normalized_axis_annotation,
    normalized_ground_truth_points,
    overcount_evidence_sources,
    require_round2_split,
    summarize_round2_records,
    utc_now_iso,
)


EVALUATOR = ROOT / "scripts" / "evaluate_agent_hybrid_hold90.py"


def _load_evaluator() -> Any:
    spec = importlib.util.spec_from_file_location(
        "matcurvs_hold90_eval_helpers",
        EVALUATOR,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load Hold90 evaluator helpers")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _git_state() -> dict[str, Any]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    return {
        "commit": commit or "unknown",
        "working_tree_dirty": bool(status.strip()),
        "git_tracked_state_not_modified_by_evaluation": True,
    }


def _model_fingerprint(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    candidates = [
        ("foreground", cfg.get("foreground_checkpoint")),
        ("instance_router", cfg.get("instance_router_checkpoint")),
        ("axis", cfg.get("axis_checkpoint")),
        ("legend", cfg.get("legend_checkpoint")),
        ("evidence_ranker", cfg.get("evidence_ranker_model")),
        ("curve_connection_scorer", cfg.get("curve_connection_scorer_model")),
    ]
    result = []
    for role, raw_path in candidates:
        if not raw_path:
            result.append({"role": role, "present": False, "shares_sha256": None})
            continue
        path = Path(str(raw_path))
        result.append({
            "role": role,
            "present": path.is_file(),
            "shares_sha256": sha256_file(path) if path.is_file() else None,
            "size_bytes": path.stat().st_size if path.is_file() else None,
        })
    return result


def _panel_output_id(run_id: str, sample_id: str) -> str:
    digest = hashlib.sha1(sample_id.encode("utf-8")).hexdigest()[:10]
    return f"round2_{run_id}_{digest}"


def _runtime_environment(
    *,
    output_dir: Path,
    cache_root: Path,
    output_root: Path,
) -> dict[str, str]:
    previous = {
        key: os.environ.get(key)
        for key in (
            "MATCURVS_CACHE_ROOT",
            "MATCURVS_OUTPUT_ROOT",
            "MATCURVS_DISABLE_RULES",
            "MATCURVS_ENABLE_EXPERIMENTAL_RULES",
            "OPENBLAS_NUM_THREADS",
            "OMP_NUM_THREADS",
        )
    }
    os.environ["MATCURVS_CACHE_ROOT"] = str(cache_root)
    os.environ["MATCURVS_OUTPUT_ROOT"] = str(output_root)
    os.environ.pop("MATCURVS_DISABLE_RULES", None)
    # The project environment can expose many cores; OpenBLAS otherwise warns
    # and may abort during nested CV/model calls.  This does not change outputs.
    os.environ["OPENBLAS_NUM_THREADS"] = "8"
    os.environ["OMP_NUM_THREADS"] = "8"
    return previous  # type: ignore[return-value]


def _restore_environment(previous: dict[str, str | None]) -> None:
    for key, value in previous.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


def _evaluate_panel(
    *,
    row: dict[str, Any],
    image_path: Path,
    annotation_path: Path,
    run_id: str,
    cache_parent: Path,
    output_parent: Path,
    extract_curves: Any,
    evaluator: Any,
    pipeline_fingerprint: str,
    batch_digest: str,
) -> dict[str, Any]:
    import cv2

    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"cannot decode governed image for {row['sample_id']}")
    annotation = json.loads(annotation_path.read_text(encoding="utf-8"))
    shape = (int(image.shape[0]), int(image.shape[1]))
    gt_points = normalized_ground_truth_points(annotation)
    gt_masks = [evaluator._rasterize(points, shape) for points in gt_points]
    n_gt = len(gt_masks)
    if n_gt != int(row.get("annotation_curve_count") or 0):
        raise ValueError(
            f"normalized annotation count mismatch for {row['sample_id']}: "
            f"{n_gt} != {row.get('annotation_curve_count')}"
        )

    cache_root = cache_parent / f"{row['sample_id']}_{uuid.uuid4().hex[:8]}"
    cache_root.mkdir(parents=True, exist_ok=False)
    output_root = output_parent / (
        _panel_output_id(run_id, str(row["sample_id"]))
        + "_"
        + uuid.uuid4().hex[:8]
    )
    output_root.mkdir(parents=True, exist_ok=False)
    previous_env = _runtime_environment(
        output_dir=cache_parent,
        cache_root=cache_root,
        output_root=output_root,
    )
    started = time.perf_counter()
    payload: dict[str, Any] = {}
    error_text = ""
    try:
        payload = extract_curves(
            str(image_path),
            pixel_only=False,
            output_id=_panel_output_id(run_id, str(row["sample_id"])),
        )
    except Exception as exc:  # noqa: BLE001 - recorded as an evaluation result
        error_text = f"{type(exc).__name__}: {exc}"
    finally:
        _restore_environment(previous_env)
    elapsed = time.perf_counter() - started

    tool_result = payload.get("result") if isinstance(payload.get("result"), dict) else {}
    params = payload.get("params") if isinstance(payload.get("params"), dict) else {}
    count_resolution = (
        params.get("count_resolution")
        if isinstance(params.get("count_resolution"), dict)
        else {}
    )
    arbiter = (
        count_resolution.get("auto_k_arbiter")
        if isinstance(count_resolution.get("auto_k_arbiter"), dict)
        else {}
    )
    pred_points = evaluator._prediction_points(tool_result)
    pred_masks = [evaluator._rasterize(points, shape) for points in pred_points]
    n_pred = len(pred_masks)
    matched_ious, mean_iou = evaluator._match(gt_masks, pred_masks)
    matched_counts = {
        key: sum(float(value) >= threshold for value in matched_ious)
        for key, threshold in (("lr05", 0.5), ("lr06", 0.6), ("lr07", 0.7))
    }
    panel_lr = {
        key: (count / n_gt if n_gt else 0.0)
        for key, count in matched_counts.items()
    }
    range_aligned = evaluator._range_aligned_evaluation(
        gt_points,
        pred_points,
        normalized_axis_annotation(annotation),
        tool_result,
        shape,
    )
    execution_error = bool(error_text or not payload) or (
        bool(payload.get("error")) and not tool_result
    )
    direction = classify_count_error(
        n_gt,
        n_pred if not execution_error else None,
        execution_error=execution_error,
    )
    root_cause = attribute_count_error(
        truth=n_gt,
        final_count=n_pred,
        count_resolution=count_resolution,
        execution_error=execution_error,
    )
    curve_quality = (
        tool_result.get("curve_quality")
        if isinstance(tool_result.get("curve_quality"), dict)
        else {}
    )
    calibration = (
        tool_result.get("calibration")
        if isinstance(tool_result.get("calibration"), dict)
        else {}
    )
    review_required = bool(
        execution_error
        or arbiter.get("review_required")
        or (curve_quality and not curve_quality.get("passed", True))
        or tool_result.get("label_binding_review_required")
    )
    failure_text = error_text or str(payload.get("error") or tool_result.get("error") or "")
    record: dict[str, Any] = {
        "schema_version": "mat-ai/matcurvs-round2-panel/v1",
        "run_id": run_id,
        "batch_digest": batch_digest,
        "pipeline_source_fingerprint": pipeline_fingerprint,
        "sample_id": str(row["sample_id"]),
        "paper_id": str(row.get("paper_id") or ""),
        "split": str(row.get("split") or ""),
        "difficulty_tags": list(row.get("difficulty_tags") or []),
        "n_gt": n_gt,
        "n_pred": n_pred,
        "exact_count": direction == "exact",
        "count_direction": direction,
        "abs_count_error": abs(n_gt - n_pred) if not execution_error else None,
        "count_error_root_cause": root_cause,
        "selected_count": _safe_int(
            count_resolution.get("selected_count", count_resolution.get("count"))
        ),
        "count_resolution_source": str(count_resolution.get("source") or "unknown"),
        "count_resolution_basis": str(count_resolution.get("basis") or ""),
        "count_resolution_confidence": _safe_float(
            count_resolution.get("confidence")
        ),
        "legend_candidate": _safe_int(count_resolution.get("legend_candidate")),
        "legend_labels": list(count_resolution.get("legend_labels") or []),
        "rejected_fragments": _safe_int(count_resolution.get("rejected_fragments")),
        "count_evidence": count_evidence_map(count_resolution),
        "overcount_evidence_sources": overcount_evidence_sources(
            truth=n_gt,
            count_resolution=count_resolution,
        ),
        "auto_k_arbiter_source": str(arbiter.get("source") or ""),
        "auto_k_arbiter_selected": _safe_int(arbiter.get("selected")),
        "auto_k_arbiter_best_candidate": _safe_int(
            arbiter.get("best_candidate")
        ),
        "auto_k_arbiter_selected_score": _safe_float(
            arbiter.get("selected_score")
        ),
        "auto_k_arbiter_scores": dict(arbiter.get("scores") or {}),
        "auto_k_evidence": [
            dict(item)
            for item in arbiter.get("evidence") or []
            if isinstance(item, dict)
        ],
        "auto_k_arbiter_margin": _safe_float(arbiter.get("margin")),
        "auto_k_arbiter_review_required": bool(arbiter.get("review_required")),
        "matched_ious": [round(float(value), 6) for value in matched_ious],
        "matched_counts": matched_counts,
        "panel_lr": panel_lr,
        "mean_matched_iou": round(float(mean_iou), 6),
        **range_aligned,
        "engine_source": str(payload.get("source") or tool_result.get("engine") or ""),
        "method": str(tool_result.get("method") or ""),
        "tool_status": str(payload.get("status") or ""),
        "fallback_tool": tool_result.get("fallback_tool"),
        "degradation_reasons": list(
            payload.get("degradation_reasons")
            or tool_result.get("degradation_reasons")
            or []
        ),
        "attempts": _safe_int(payload.get("attempts")),
        "curve_quality_passed": curve_quality.get("passed"),
        "curve_quality_reasons": list(curve_quality.get("reasons") or []),
        "curve_count_guard": tool_result.get("curve_count_guard"),
        "curve_fragment_filter": tool_result.get("curve_fragment_filter"),
        "axis_x_calibrated": calibration.get("x_axis_calibrated"),
        "coordinate_space": calibration.get("coordinate_space"),
        "label_binding_review_required": bool(
            tool_result.get("label_binding_review_required")
        ),
        "review_required": review_required,
        "execution_error": execution_error,
        "error": failure_text,
        "latency_seconds": round(float(elapsed), 3),
        "cold_cache_root_was_empty": True,
        "output_artifacts_isolated": True,
        "output_artifact_count": sum(
            1 for path in output_root.rglob("*") if path.is_file()
        ),
    }
    return record


def _safe_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _safe_float(value: Any) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed == parsed else None


def run_round2_baseline(
    *,
    dataset_dir: Path,
    split: str,
    output_dir: Path,
    run_id: str,
    limit: int = 0,
    resume: bool = False,
    experimental_rules: list[str] | None = None,
    allow_holdout: bool = False,
    quiet: bool = False,
) -> dict[str, Any]:
    normalized_split = require_round2_split(
        split,
        allow_holdout=allow_holdout,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    view = load_governed_dataset(
        dataset_dir,
        "curve_count",
        splits=(normalized_split,),
        verify_dataset=True,
    )
    rows = view.records(normalized_split)
    if limit > 0:
        rows = rows[:limit]
    batch = build_batch_manifest(
        dataset_id=view.dataset_id,
        dataset_version=view.dataset_version,
        dataset_digest=view.dataset_digest,
        sample_manifest_sha256=view.sample_manifest_sha256,
        usage_snapshot_digest=view.snapshot_digest,
        split=normalized_split,
        rows=rows,
        excluded=view.exclusions,
        allow_holdout=allow_holdout,
    )
    if limit > 0:
        batch["limited_to"] = limit
        batch["batch_digest"] = stable_sha256(batch["panels"])
    batch_path = output_dir / f"round2_{normalized_split}_batch_manifest.json"
    write_json(batch_path, batch)

    samples_path = output_dir / f"round2_{normalized_split}_samples.jsonl"
    existing: dict[str, dict[str, Any]] = {}
    if resume and samples_path.is_file():
        for record in read_jsonl(samples_path):
            if (
                record.get("batch_digest") == batch["batch_digest"]
                and not record.get("execution_error")
            ):
                existing[str(record["sample_id"])] = record

    # Cache/output namespaces are created before importing MatCurvs so both the
    # production path and every fallback write only into the isolated directory.
    cache_parent = output_dir / "cold_caches" / normalized_split / run_id
    output_parent = output_dir / "isolated_outputs" / normalized_split / run_id
    cache_parent.mkdir(parents=True, exist_ok=True)
    output_parent.mkdir(parents=True, exist_ok=True)
    pipeline_fingerprint: str | None = None
    rule_runtime_fingerprint: str | None = None
    cfg: dict[str, Any] = {}
    run_started = time.perf_counter()
    rule_env_name = "MATCURVS_ENABLE_EXPERIMENTAL_RULES"
    previous_rule_env = os.environ.get(rule_env_name)
    normalized_rules = sorted({
        str(rule).strip().lower().replace("-", "_")
        for rule in (experimental_rules or [])
        if str(rule).strip()
    })
    unknown_rules = sorted(set(normalized_rules) - set(EXPERIMENTAL_RULES))
    if unknown_rules:
        raise ValueError(
            "unknown experimental rules: " + ", ".join(unknown_rules)
        )
    if normalized_rules:
        os.environ[rule_env_name] = ",".join(normalized_rules)
    else:
        os.environ.pop(rule_env_name, None)
    base_env = _runtime_environment(
        output_dir=output_dir,
        cache_root=cache_parent,
        output_root=output_parent,
    )
    try:
        from mcp_servers import matcurvs_tool

        pipeline_fingerprint = str(matcurvs_tool._PIPELINE_SOURCE_FINGERPRINT)
        rule_runtime_fingerprint = str(
            matcurvs_tool._rule_runtime_fingerprint()
        )
        cfg = matcurvs_tool._load_cfg()
        evaluator = _load_evaluator()
        records: list[dict[str, Any]] = []
        for index, row in enumerate(rows, start=1):
            sample_id = str(row["sample_id"])
            if sample_id in existing:
                records.append(existing[sample_id])
                continue
            record = _evaluate_panel(
                row=dict(row),
                image_path=view.image_path(row),
                annotation_path=view.normalized_annotation_path(row),
                run_id=run_id,
                cache_parent=cache_parent,
                output_parent=output_parent,
                extract_curves=matcurvs_tool.extract_curves,
                evaluator=evaluator,
                pipeline_fingerprint=pipeline_fingerprint,
                batch_digest=str(batch["batch_digest"]),
            )
            records.append(record)
            write_jsonl(samples_path, records)
            if not quiet:
                print(
                    f"[{index}/{len(rows)}] {sample_id} "
                    f"gt={record['n_gt']} pred={record['n_pred']} "
                    f"{record['count_direction']} {record['latency_seconds']:.2f}s",
                    flush=True,
                )
    finally:
        _restore_environment(base_env)
        if previous_rule_env is None:
            os.environ.pop(rule_env_name, None)
        else:
            os.environ[rule_env_name] = previous_rule_env

    summary = summarize_round2_records(records)
    breakdowns = build_breakdowns(records)
    report = {
        "schema_version": ROUND2_BASELINE_SCHEMA,
        "experiment_id": f"matcurvs-round2-{normalized_split}-{run_id}",
        "created_at": utc_now_iso(),
        "dataset": {
            "id": view.dataset_id,
            "version": view.dataset_version,
            "digest": view.dataset_digest,
            "sample_manifest_sha256": view.sample_manifest_sha256,
            "usage_snapshot_digest": view.snapshot_digest,
            "split": normalized_split,
            "usage_view_counts": {
                "panels": len(rows),
                "curves": sum(int(row["annotation_curve_count"]) for row in rows),
                "papers": len({str(row["paper_id"]) for row in rows}),
            },
            "excluded_by_governance_count": len(view.exclusions),
            "excluded_by_governance": list(view.exclusions),
        },
        "protocol": {
            "round": 2,
            "allowed_splits": (
                ["holdout"] if normalized_split == "holdout" else ["train", "val"]
            ),
            "holdout_used": normalized_split == "holdout",
            "formal_holdout_gate": normalized_split == "holdout",
            "holdout_tuning_allowed": False,
            "production_models_modified": False,
            "production_services_modified": False,
            "cache_policy": "unique empty namespace per panel",
            "coordinate_space": "native image pixels; range-aligned reported separately",
            "oracle_k_used": False,
            "automatic_curve_count": True,
            "experimental_rules": normalized_rules,
        },
        "batch": {
            "batch_digest": batch["batch_digest"],
            "panel_count": batch["panel_count"],
            "curve_count": batch["curve_count"],
            "paper_count": batch["paper_count"],
            "excluded_count": batch["excluded_count"],
            "grouped_cv": batch["grouped_cv"],
            "manifest": batch_path.name,
            "samples": samples_path.name,
        },
        "metrics": summary,
        "breakdowns": breakdowns,
        "provenance": {
            "command": shlex.join(sys.argv),
            "git": _git_state(),
            "pipeline_source_fingerprint": pipeline_fingerprint,
            "rule_runtime_fingerprint": rule_runtime_fingerprint,
            "config_sha256": sha256_file(ROOT / "config.json"),
            "model_fingerprints": _model_fingerprint(cfg),
            "records_sha256": stable_sha256(records),
            "elapsed_seconds": round(float(time.perf_counter() - run_started), 3),
            "completed_panels": len(records),
            "planned_panels": len(rows),
        },
        "limitations": [
            "This batch evaluates curve-count selection and pixel trajectory recovery; it does not provide legend-label, peak-position, oxidation-state, or phase-identification ground truth.",
            "Heuristic confidence and quality fields are not calibrated probabilities.",
            "Range-aligned results measure shared-frame structure only and are not physical-coordinate accuracy.",
            "Execution failures, if any, contribute a zero-curve prediction to end-to-end metrics and remain separately auditable.",
        ],
    }
    report_path = output_dir / f"round2_{normalized_split}_baseline.json"
    write_json(report_path, report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=ROOT / "data/governance/matcurvs_l1_stage4_v1",
    )
    parser.add_argument("--split", choices=("train", "validation"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-id", default="")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--experimental-rule",
        action="append",
        default=[],
        help="Opt in one canonical experimental rule; repeat for multiple rules.",
    )
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()
    run_id = args.run_id or f"baseline_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    try:
        report = run_round2_baseline(
            dataset_dir=args.dataset_dir.resolve(),
            split=args.split,
            output_dir=args.output_dir.resolve(),
            run_id=run_id,
            limit=max(0, int(args.limit)),
            resume=bool(args.resume),
            experimental_rules=list(args.experimental_rule),
        )
    except (OSError, ValueError, ModelOptimizationError) as exc:
        code = getattr(exc, "code", "round2_baseline_failed")
        payload = {"ok": False, "error": {"code": code, "message": str(exc)}}
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 2
    if args.as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        metrics = report["metrics"]
        print(
            f"round2 {report['dataset']['split']} | panels={metrics['panels']} "
            f"exact={metrics['exact_k_rate']:.4f} "
            f"MAE={metrics['mean_abs_error']:.4f} "
            f"LR@0.5={metrics['panel_lr05']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
