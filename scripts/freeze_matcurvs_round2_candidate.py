#!/usr/bin/env python3
"""Freeze the round-2 short-span candidate before any Holdout evaluation."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from matcurvs_patch.data_governance.contracts import (  # noqa: E402
    read_json,
    sha256_file,
    stable_sha256,
    write_json,
)
from matcurvs_patch.model_optimization.contracts import (  # noqa: E402
    ModelOptimizationError,
)
from matcurvs_patch.model_optimization.round2_gate import (  # noqa: E402
    ROUND2_CANDIDATE_FREEZE_SCHEMA,
    ROUND2_CANDIDATE_ID,
    ROUND2_RULE_NAME,
    ROUND2_RULE_THRESHOLD,
    candidate_freeze_digest,
    reference_report_summary,
    runtime_component_fingerprints,
    validate_candidate_freeze,
)
from matcurvs_patch.model_optimization.round2_validation import utc_now_iso  # noqa: E402
from mcp_servers.curve_tracking_utils import (  # noqa: E402
    EXPERIMENTAL_RULES_ENV,
    SHORT_SPAN_CURVE_FILTER_PROTECTED_FIGURE_KINDS,
)


SOURCE_FILES = (
    "mcp_servers/_compat.py",
    "mcp_servers/curve_overlay_utils.py",
    "mcp_servers/curve_tracking_utils.py",
    "mcp_servers/matcurvs_tool.py",
    "matcurvs_patch/lite_engine.py",
    "matcurvs_patch/evidence_ranker.py",
    "matcurvs_patch/official_pipeline.py",
    "matcurvs_patch/plottracer_adapter.py",
    "matcurvs_patch/foreground_engine.py",
    "matcurvs_patch/precision_engine.py",
    "matcurvs_patch/model_optimization/dataset.py",
    "matcurvs_patch/model_optimization/round2_validation.py",
    "matcurvs_patch/model_optimization/round2_gate.py",
    "matcurvs_patch/data_governance/contracts.py",
    "matcurvs_patch/runtime/model_runtime.py",
    "scripts/run_matcurvs_round2_baseline.py",
    "scripts/run_matcurvs_round2_holdout_gate.py",
    "scripts/evaluate_matcurvs_round2_span_filter.py",
    "scripts/evaluate_agent_hybrid_hold90.py",
    "scripts/calibrate_axis_ocr.py",
    "scripts/rapid_ocr_json.py",
)


REFERENCE_REPORTS = (
    {
        "name": "baseline_train",
        "kind": "round2_baseline_report",
        "path": "data/reports/matcurvs_round2/baseline_train_v1/round2_train_baseline.json",
        "samples_path": "data/reports/matcurvs_round2/baseline_train_v1/round2_train_samples.jsonl",
        "split": "train",
    },
    {
        "name": "candidate_train",
        "kind": "round2_baseline_report",
        "path": "data/reports/matcurvs_round2/integrated_span_filter_train_v3/round2_train_baseline.json",
        "samples_path": "data/reports/matcurvs_round2/integrated_span_filter_train_v3/round2_train_samples.jsonl",
        "split": "train",
    },
    {
        "name": "baseline_validation",
        "kind": "round2_baseline_report",
        "path": "data/reports/matcurvs_round2/baseline_val_v1/round2_val_baseline.json",
        "samples_path": "data/reports/matcurvs_round2/baseline_val_v1/round2_val_samples.jsonl",
        "split": "val",
    },
    {
        "name": "candidate_validation",
        "kind": "round2_baseline_report",
        "path": "data/reports/matcurvs_round2/integrated_span_filter_val_v3/round2_val_baseline.json",
        "samples_path": "data/reports/matcurvs_round2/integrated_span_filter_val_v3/round2_val_samples.jsonl",
        "split": "val",
    },
    {
        "name": "scoped_threshold_selection",
        "kind": "round2_span_filter_report",
        "path": "data/reports/matcurvs_round2/span_filter_scoped_candidate_v1/round2_span_filter_report.json",
        "threshold": ROUND2_RULE_THRESHOLD,
    },
)


def _git_state(project_root: Path) -> dict[str, Any]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=project_root,
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=project_root,
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    return {
        "commit": commit or "unknown",
        "working_tree_dirty": bool(status.strip()),
        "status_sha256": hashlib.sha256(status.encode("utf-8")).hexdigest(),
    }


def _model_fingerprint(cfg: dict[str, Any], project_root: Path) -> list[dict[str, Any]]:
    candidates = (
        ("foreground", cfg.get("foreground_checkpoint")),
        ("instance_router", cfg.get("instance_router_checkpoint")),
        ("axis", cfg.get("axis_checkpoint")),
        ("legend", cfg.get("legend_checkpoint")),
        ("evidence_ranker", cfg.get("evidence_ranker_model")),
        ("curve_connection_scorer", cfg.get("curve_connection_scorer_model")),
    )
    result = []
    for role, raw_path in candidates:
        if not raw_path:
            result.append({
                "role": role,
                "present": False,
                "shares_sha256": None,
                "size_bytes": None,
            })
            continue
        path = Path(str(raw_path))
        if not path.is_absolute():
            path = project_root / path
        result.append({
            "role": role,
            "present": path.is_file(),
            "shares_sha256": sha256_file(path) if path.is_file() else None,
            "size_bytes": path.stat().st_size if path.is_file() else None,
        })
    return result


def _source_manifest(project_root: Path) -> tuple[dict[str, str], str]:
    files: dict[str, str] = {}
    missing = []
    paths = {
        path.resolve()
        for path in (project_root / "matcurvs_patch").rglob("*.py")
        if path.is_file()
    }
    for relative in SOURCE_FILES:
        path = project_root / relative
        if not path.is_file():
            missing.append(relative)
            continue
        paths.add(path.resolve())
    if missing:
        raise ModelOptimizationError(
            "candidate_source_missing",
            "frozen source files are missing: " + ", ".join(missing),
        )
    for path in sorted(paths):
        files[str(path.relative_to(project_root.resolve()))] = sha256_file(path)
    return files, stable_sha256(files)


def _runtime_fingerprints(project_root: Path) -> dict[str, str]:
    previous = os.environ.get(EXPERIMENTAL_RULES_ENV)
    try:
        os.environ.pop(EXPERIMENTAL_RULES_ENV, None)
        from mcp_servers import matcurvs_tool

        pipeline = str(matcurvs_tool._PIPELINE_SOURCE_FINGERPRINT)
        default_rules = str(matcurvs_tool._rule_runtime_fingerprint())
        os.environ[EXPERIMENTAL_RULES_ENV] = ROUND2_RULE_NAME
        candidate_rules = str(matcurvs_tool._rule_runtime_fingerprint())
    finally:
        if previous is None:
            os.environ.pop(EXPERIMENTAL_RULES_ENV, None)
        else:
            os.environ[EXPERIMENTAL_RULES_ENV] = previous
    return {
        "pipeline_source_fingerprint": pipeline,
        "rule_runtime_fingerprint_default": default_rules,
        "rule_runtime_fingerprint_candidate": candidate_rules,
    }


def build_candidate_freeze(project_root: Path) -> dict[str, Any]:
    """Build a self-verifying freeze without reading Holdout labels or images."""
    project_root = project_root.resolve()
    config_path = project_root / "config.json"
    cfg = (json.loads(config_path.read_text(encoding="utf-8")) or {}).get(
        "matcurvs", {}
    )
    config_sha256 = sha256_file(config_path)
    model_fingerprints = _model_fingerprint(dict(cfg), project_root)
    missing_models = [
        entry["role"] for entry in model_fingerprints if not entry["present"]
    ]
    if missing_models:
        raise ModelOptimizationError(
            "candidate_model_missing",
            "configured model files are missing: " + ", ".join(missing_models),
        )
    source_files, source_tree_digest = _source_manifest(project_root)
    runtime_fingerprints = _runtime_fingerprints(project_root)
    runtime_components = runtime_component_fingerprints(cfg, project_root)

    dataset_dir = project_root / "data/governance/matcurvs_l1_stage4_v1"
    dataset_manifest = read_json(dataset_dir / "dataset_manifest.json")
    dataset = {
        "id": str(dataset_manifest.get("source") or ""),
        "version": str(dataset_manifest.get("dataset_version") or ""),
        "digest": str(dataset_manifest.get("dataset_digest") or ""),
        "sample_manifest_sha256": str(
            (dataset_manifest.get("manifest_sha256") or {}).get("samples") or ""
        ),
        "holdout_lock_digest": str(
            dataset_manifest.get("holdout_lock_digest") or ""
        ),
        "sample_count": int(dataset_manifest.get("sample_count") or 0),
        "curve_count": int(dataset_manifest.get("curve_count") or 0),
        "split_counts": dict(dataset_manifest.get("split_counts") or {}),
        "holdout_evaluated_before_freeze": False,
    }

    reference_reports = []
    for item in REFERENCE_REPORTS:
        relative = item["path"]
        path = project_root / relative
        if not path.is_file():
            raise ModelOptimizationError(
                "reference_report_missing",
                f"required Train/Validation evidence is missing: {relative}",
            )
        report = read_json(path)
        report_dataset = report.get("dataset") or {}
        for key in ("digest", "id", "version"):
            if report_dataset.get(key) != dataset[key]:
                raise ModelOptimizationError(
                    "reference_report_dataset_mismatch",
                    f"{relative} dataset {key} does not match the current manifest",
                )
        provenance = report.get("provenance") or {}
        if item["name"].startswith("candidate_"):
            if provenance.get("pipeline_source_fingerprint") != runtime_fingerprints[
                "pipeline_source_fingerprint"
            ]:
                raise ModelOptimizationError(
                    "reference_report_code_stale",
                    f"{relative} was produced by different pipeline code",
                )
            if provenance.get("rule_runtime_fingerprint") != runtime_fingerprints[
                "rule_runtime_fingerprint_candidate"
            ]:
                raise ModelOptimizationError(
                    "reference_report_rule_stale",
                    f"{relative} was produced with a different rule runtime",
                )
            if provenance.get("config_sha256") != config_sha256:
                raise ModelOptimizationError(
                    "reference_report_config_stale",
                    f"{relative} was produced with a different config.json",
                )
        threshold = item.get("threshold")
        entry: dict[str, Any] = {
            "name": item["name"],
            "kind": item["kind"],
            "path": relative,
            "sha256": sha256_file(path),
            "dataset_digest": str(report_dataset.get("digest") or ""),
            "summary": reference_report_summary(
                report,
                kind=item["kind"],
                threshold=threshold,
            ),
        }
        if item.get("split"):
            entry["split"] = item["split"]
        if item.get("samples_path"):
            samples_path = project_root / item["samples_path"]
            if not samples_path.is_file():
                raise ModelOptimizationError(
                    "reference_samples_missing",
                    f"required Train/Validation samples are missing: {item['samples_path']}",
                )
            entry["samples_path"] = item["samples_path"]
            entry["samples_sha256"] = sha256_file(samples_path)
        if item["name"].startswith("candidate_"):
            entry["expected_pipeline_source_fingerprint"] = provenance.get(
                "pipeline_source_fingerprint"
            )
            entry["expected_rule_runtime_fingerprint"] = provenance.get(
                "rule_runtime_fingerprint"
            )
        reference_reports.append(entry)

    expected_output = "data/reports/matcurvs_round2/formal_holdout_gate_v1"
    if (project_root / expected_output).exists():
        raise ModelOptimizationError(
            "formal_holdout_output_already_exists",
            "the formal Holdout output directory already exists; refusing a second freeze",
        )
    ledger_path = (
        project_root
        / "data/reports/matcurvs_round2/formal_holdout_execution_ledger"
        / f"{ROUND2_CANDIDATE_ID}.json"
    )
    if ledger_path.exists():
        raise ModelOptimizationError(
            "formal_holdout_already_executed",
            "the one-shot Holdout gate already has an execution record",
        )

    freeze: dict[str, Any] = {
        "schema_version": ROUND2_CANDIDATE_FREEZE_SCHEMA,
        "created_at": utc_now_iso(),
        "candidate_id": ROUND2_CANDIDATE_ID,
        "candidate_version": "1.0.0",
        "candidate_snapshot": True,
        "release_manifest": False,
        "official": False,
        "release_ready": False,
        "holdout_evaluated_before_freeze": False,
        "production_applied": False,
        "rule": {
            "name": ROUND2_RULE_NAME,
            "threshold": ROUND2_RULE_THRESHOLD,
            "default_enabled": False,
            "opt_in_environment_variable": EXPERIMENTAL_RULES_ENV,
            "protected_figure_kinds": sorted(
                SHORT_SPAN_CURVE_FILTER_PROTECTED_FIGURE_KINDS
            ),
            "minimum_kept_curves": 1,
            "unknown_geometry_policy": "preserve",
        },
        "source_fingerprints": {
            **runtime_fingerprints,
            "source_tree_sha256": source_tree_digest,
            "source_files_sha256": source_files,
        },
        "config_sha256": config_sha256,
        "model_fingerprints": model_fingerprints,
        "runtime_components": runtime_components,
        "dataset": dataset,
        "reference_reports": reference_reports,
        "gate_policy": {
            "exact_k_rate": {
                "direction": "maximize",
                "min_gain": 0.02,
                "strict": True,
            },
            "mean_abs_error": {
                "direction": "minimize",
                "min_reduction": 0.02,
                "strict": True,
            },
            "within_1_rate": {
                "direction": "maximize",
                "max_drop": 0.0,
            },
            "panel_lr05": {
                "direction": "maximize",
                "max_drop": 0.01,
            },
            "curve_weighted_lr05": {
                "direction": "maximize",
                "max_drop": 0.01,
            },
            "mean_matched_iou": {
                "direction": "maximize",
                "max_drop": 0.005,
            },
            "execution_error_rate": {
                "direction": "minimize",
                "max_increase": 0.0,
            },
            "fallback_rate": {
                "direction": "minimize",
                "max_increase": 0.0,
            },
            "review_required_rate": {
                "direction": "minimize",
                "max_increase": 0.0,
            },
            "latency_p95_seconds": {
                "direction": "minimize",
                "max_relative_increase": 0.25,
            },
            "paired_exact_count": {
                "max_regressions": 1,
                "require_regressions_lt_fixes": True,
            },
        },
        "gate_contract": {
            "split": "holdout",
            "single_use": True,
            "expected_output_dir": expected_output,
            "execution_order": ["baseline", "candidate"],
            "baseline_experimental_rules": [],
            "candidate_experimental_rules": [ROUND2_RULE_NAME],
            "cache_policy": "fresh_empty_namespace_per_panel_per_arm",
            "coordinate_space": "native image pixels",
            "same_environment_required": True,
            "block_on_context_mismatch": True,
            "post_holdout_tuning_allowed": False,
        },
        "gc_and_runtime": {
            "git": _git_state(project_root),
            "python_version": platform.python_version(),
            "platform": platform.platform(),
        },
        "known_limitations": [
            "The rule can remove short fragments but cannot recover missing curves, so under-count errors are out of scope.",
            "The benchmark measures curve count and pixel-space trajectory recovery; it does not validate legend labels, peak chemistry, physical coordinates or phase identity.",
            "Energy, EIS and XPS deconvolution figure kinds are protected by rule design but lack independent Holdout validation in this round.",
            "Cold-cache latency is measured on one host and is a stability guard, not a portable performance benchmark.",
            "Passing this gate allows only a later configuration rollout review; it does not imply release_ready=true or create a release manifest.",
        ],
    }
    freeze["freeze_digest"] = candidate_freeze_digest(freeze)
    validate_candidate_freeze(freeze)
    return freeze


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data/reports/matcurvs_round2/span_filter_scoped_candidate_v1/candidate_freeze.json",
    )
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()
    output = args.output.resolve()
    try:
        if output.exists():
            raise ModelOptimizationError(
                "candidate_freeze_already_exists",
                "refusing to overwrite an existing candidate freeze",
            )
        freeze = build_candidate_freeze(ROOT)
        write_json(output, freeze)
    except (OSError, ValueError, ModelOptimizationError) as exc:
        code = getattr(exc, "code", "candidate_freeze_failed")
        print(
            json.dumps(
                {"ok": False, "error": {"code": code, "message": str(exc)}},
                ensure_ascii=False,
                indent=2,
            )
        )
        return 2
    if args.as_json:
        print(json.dumps(freeze, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print(
            f"candidate={freeze['candidate_id']} "
            f"freeze_digest={freeze['freeze_digest']} output={output}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
