#!/usr/bin/env python3
"""Run the single pre-frozen MatCurvs round-2 Holdout gate.

The command verifies the frozen candidate first, reserves a one-shot ledger
entry, then evaluates the same code path with the rule disabled and enabled.
It never changes production configuration, models, services or release state.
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
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from matcurvs_patch.data_governance.contracts import (  # noqa: E402
    read_json,
    read_jsonl,
    sha256_file,
    stable_sha256,
    write_json,
)
from matcurvs_patch.model_optimization.contracts import (  # noqa: E402
    ModelOptimizationError,
)
from matcurvs_patch.model_optimization.round2_gate import (  # noqa: E402
    ROUND2_HOLDOUT_EXECUTION_SCHEMA,
    ROUND2_RULE_NAME,
    assess_holdout_gate,
    runtime_component_fingerprints,
    validate_candidate_freeze,
    validate_reference_reports,
)
from matcurvs_patch.model_optimization.round2_validation import utc_now_iso  # noqa: E402
from scripts.run_matcurvs_round2_baseline import (  # noqa: E402
    run_round2_baseline,
)


PROTOCOL_PATH = ROOT / "configs" / "evaluation" / "protocol.v1.json"
EVALUATION_VALIDATOR = ROOT / "scripts" / "validate_evaluation_report.py"
LEDGER_DIR_NAME = "formal_holdout_execution_ledger"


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


def _model_fingerprint(
    cfg: dict[str, Any],
    project_root: Path,
) -> list[dict[str, Any]]:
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


def _canonical_models(rows: Any) -> list[dict[str, Any]]:
    if not isinstance(rows, list):
        return []
    normalized = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        normalized.append({
            "role": str(row.get("role") or ""),
            "present": bool(row.get("present")),
            "shares_sha256": row.get("shares_sha256"),
            "size_bytes": row.get("size_bytes"),
        })
    return sorted(normalized, key=lambda item: item["role"])


def _runtime_fingerprints() -> dict[str, str]:
    env_name = "MATCURVS_ENABLE_EXPERIMENTAL_RULES"
    previous = os.environ.get(env_name)
    try:
        os.environ.pop(env_name, None)
        from mcp_servers import matcurvs_tool

        pipeline = str(matcurvs_tool._PIPELINE_SOURCE_FINGERPRINT)
        default_rules = str(matcurvs_tool._rule_runtime_fingerprint())
        os.environ[env_name] = ROUND2_RULE_NAME
        candidate_rules = str(matcurvs_tool._rule_runtime_fingerprint())
    finally:
        if previous is None:
            os.environ.pop(env_name, None)
        else:
            os.environ[env_name] = previous
    return {
        "pipeline_source_fingerprint": pipeline,
        "rule_runtime_fingerprint_default": default_rules,
        "rule_runtime_fingerprint_candidate": candidate_rules,
    }


def verify_frozen_environment(
    *,
    freeze: dict[str, Any],
    project_root: Path,
    dataset_dir: Path,
) -> dict[str, Any]:
    """Verify every precommitted code, model, config and evidence identity."""
    project_root = project_root.resolve()
    source = freeze.get("source_fingerprints") or {}
    declared_files = source.get("source_files_sha256")
    if not isinstance(declared_files, dict) or not declared_files:
        raise ModelOptimizationError(
            "frozen_source_manifest_missing",
            "candidate freeze is missing source_files_sha256",
        )
    current_files: dict[str, str] = {}
    for relative, expected in sorted(declared_files.items()):
        path = (project_root / str(relative)).resolve()
        if not path.is_relative_to(project_root) or not path.is_file():
            raise ModelOptimizationError(
                "frozen_source_file_missing",
                f"frozen source file is missing or escapes the project: {relative}",
            )
        current = sha256_file(path)
        if current != expected:
            raise ModelOptimizationError(
                "frozen_source_changed",
                f"frozen source file changed after candidate freeze: {relative}",
            )
        current_files[str(relative)] = current
    if stable_sha256(current_files) != source.get("source_tree_sha256"):
        raise ModelOptimizationError(
            "frozen_source_tree_mismatch",
            "frozen source tree digest does not match",
        )

    config_path = project_root / "config.json"
    if sha256_file(config_path) != freeze.get("config_sha256"):
        raise ModelOptimizationError(
            "frozen_config_changed",
            "config.json changed after candidate freeze",
        )
    cfg = (json.loads(config_path.read_text(encoding="utf-8")) or {}).get(
        "matcurvs", {}
    )
    current_models = _model_fingerprint(dict(cfg), project_root)
    if _canonical_models(current_models) != _canonical_models(
        freeze.get("model_fingerprints")
    ):
        raise ModelOptimizationError(
            "frozen_model_changed",
            "one or more configured model assets changed after candidate freeze",
        )
    current_components = runtime_component_fingerprints(cfg, project_root)
    if current_components != freeze.get("runtime_components"):
        raise ModelOptimizationError(
            "frozen_runtime_component_changed",
            "external MatCurvs, Plottracer or PaddleOCR assets changed after candidate freeze",
        )

    runtime = _runtime_fingerprints()
    for key, value in runtime.items():
        if source.get(key) != value:
            raise ModelOptimizationError(
                "frozen_runtime_fingerprint_mismatch",
                f"runtime fingerprint changed after freeze: {key}",
            )

    git_state = _git_state(project_root)
    frozen_git = (freeze.get("gc_and_runtime") or {}).get("git") or {}
    if git_state.get("commit") != frozen_git.get("commit"):
        raise ModelOptimizationError(
            "frozen_git_commit_mismatch",
            "Git commit changed after candidate freeze",
        )

    dataset_dir = dataset_dir.resolve()
    dataset_manifest_path = dataset_dir / "dataset_manifest.json"
    dataset_manifest = read_json(dataset_manifest_path)
    frozen_dataset = freeze.get("dataset") or {}
    checks = {
        "id": str(dataset_manifest.get("source") or ""),
        "version": str(dataset_manifest.get("dataset_version") or ""),
        "digest": str(dataset_manifest.get("dataset_digest") or ""),
        "sample_manifest_sha256": str(
            (dataset_manifest.get("manifest_sha256") or {}).get("samples") or ""
        ),
        "holdout_lock_digest": str(
            dataset_manifest.get("holdout_lock_digest") or ""
        ),
    }
    for key, value in checks.items():
        if frozen_dataset.get(key) != value:
            raise ModelOptimizationError(
                "frozen_dataset_changed",
                f"dataset identity changed after candidate freeze: {key}",
            )
    if not (checks["id"] and checks["version"] and checks["digest"]):
        raise ModelOptimizationError(
            "dataset_identity_incomplete",
            "dataset manifest is missing identity fields",
        )

    validate_reference_reports(
        freeze.get("reference_reports"),
        freeze=freeze,
        project_root=project_root,
    )
    return {
        "source_file_count": len(current_files),
        "source_tree_sha256": source.get("source_tree_sha256"),
        "config_sha256": freeze.get("config_sha256"),
        "pipeline_source_fingerprint": runtime["pipeline_source_fingerprint"],
        "rule_runtime_fingerprint_default": runtime[
            "rule_runtime_fingerprint_default"
        ],
        "rule_runtime_fingerprint_candidate": runtime[
            "rule_runtime_fingerprint_candidate"
        ],
        "dataset_digest": checks["digest"],
        "sample_manifest_sha256": checks["sample_manifest_sha256"],
        "holdout_lock_digest": checks["holdout_lock_digest"],
    }


def _ledger_path(output_dir: Path, candidate_id: str) -> Path:
    return output_dir.parent / LEDGER_DIR_NAME / f"{candidate_id}.json"


def _reserve_one_shot_execution(
    *,
    output_dir: Path,
    project_root: Path,
    freeze: dict[str, Any],
    command: str,
) -> tuple[Path, dict[str, Any]]:
    ledger = _ledger_path(output_dir, str(freeze["candidate_id"]))
    ledger.parent.mkdir(parents=True, exist_ok=True)
    marker = {
        "schema_version": ROUND2_HOLDOUT_EXECUTION_SCHEMA,
        "candidate_id": freeze["candidate_id"],
        "freeze_digest": freeze["freeze_digest"],
        "started_at": utc_now_iso(),
        "status": "started",
        "output_dir": _relative_path(output_dir, project_root),
        "command": command,
    }
    encoded = (
        json.dumps(marker, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    try:
        descriptor = os.open(
            ledger,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL,
            0o644,
        )
    except FileExistsError as exc:
        raise ModelOptimizationError(
            "formal_holdout_gate_already_executed",
            "the one-shot Holdout gate has already been reserved or executed",
        ) from exc
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())
    return ledger, marker


def _update_ledger(ledger: Path, marker: dict[str, Any]) -> None:
    write_json(ledger, marker)


def _load_evaluation_validator() -> Any:
    spec = importlib.util.spec_from_file_location(
        "matcurvs_round2_evaluation_validator",
        EVALUATION_VALIDATOR,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load evaluation report validator")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _unified_evaluation_report(
    *,
    arm: str,
    report: dict[str, Any],
    freeze: dict[str, Any],
    command: str,
) -> dict[str, Any]:
    metrics = report.get("metrics") or {}
    dataset = report.get("dataset") or {}
    provenance = report.get("provenance") or {}
    counts = dataset.get("usage_view_counts") or {}
    rules = list((report.get("protocol") or {}).get("experimental_rules") or [])
    model_fingerprints = provenance.get("model_fingerprints") or []
    return {
        "schema_version": "materials-agent/evaluation-report/v1",
        "evaluation_id": f"{freeze['candidate_id']}-{arm}",
        "dataset": {
            "id": str(dataset.get("id") or ""),
            "version": str(dataset.get("version") or ""),
            "split": "holdout",
            "manifest_sha256": str(dataset.get("sample_manifest_sha256") or ""),
            "dataset_digest": str(dataset.get("digest") or ""),
            "locked": True,
            "tuning_allowed": False,
            "counts": {
                "panels": int(counts.get("panels") or 0),
                "curves": int(counts.get("curves") or 0),
                "papers": int(counts.get("papers") or 0),
            },
        },
        "settings": {
            "mode": "auto_k",
            "coordinate_space": "pixel",
            "scale": "native",
            "cache": "cold",
            "seeds": [1],
            "code_commit": str((provenance.get("git") or {}).get("commit") or "unknown"),
            "experimental_rules": rules,
        },
        "tasks": {
            "curve_count": {
                "status": "evaluated",
                "metrics": {
                    "exact_k_rate": float(metrics.get("exact_k_rate") or 0.0),
                    "mean_abs_error": float(metrics.get("mean_abs_error") or 0.0),
                    "within_1_rate": float(metrics.get("within_1_rate") or 0.0),
                    "over_prediction_rate": float(
                        metrics.get("over_prediction_rate") or 0.0
                    ),
                    "under_prediction_rate": float(
                        metrics.get("under_prediction_rate") or 0.0
                    ),
                },
            },
            "curve_structure": {
                "status": "evaluated",
                "metrics": {
                    "panel_lr05": float(metrics.get("panel_lr05") or 0.0),
                    "panel_lr06": float(metrics.get("panel_lr06") or 0.0),
                    "panel_lr07": float(metrics.get("panel_lr07") or 0.0),
                    "curve_weighted_lr05": float(
                        metrics.get("curve_weighted_lr05") or 0.0
                    ),
                    "curve_weighted_lr06": float(
                        metrics.get("curve_weighted_lr06") or 0.0
                    ),
                    "curve_weighted_lr07": float(
                        metrics.get("curve_weighted_lr07") or 0.0
                    ),
                    "mean_matched_iou": float(
                        metrics.get("mean_matched_iou") or 0.0
                    ),
                },
            },
        },
        "performance": {
            "gpu_integrity": "not_checked",
            "latency_ms": {
                "cold_p50": (
                    float(metrics.get("latency_p50_seconds")) * 1000.0
                    if metrics.get("latency_p50_seconds") is not None
                    else None
                ),
                "cold_p95": (
                    float(metrics.get("latency_p95_seconds")) * 1000.0
                    if metrics.get("latency_p95_seconds") is not None
                    else None
                ),
                "warm_p50": None,
                "warm_p95": None,
            },
        },
        "provenance": {
            "command": command,
            "generated_at": str(report.get("created_at") or utc_now_iso()),
            "candidate_freeze_digest": freeze["freeze_digest"],
            "pipeline_source_fingerprint": provenance.get(
                "pipeline_source_fingerprint"
            ),
            "rule_runtime_fingerprint": provenance.get("rule_runtime_fingerprint"),
            "config_sha256": provenance.get("config_sha256"),
            "records_sha256": provenance.get("records_sha256"),
            "model_fingerprints": model_fingerprints,
            "raw_round2_report_schema": report.get("schema_version"),
        },
    }


def _validate_unified_report(report: dict[str, Any]) -> dict[str, Any]:
    validator = _load_evaluation_validator()
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    result = validator.validate_evaluation_report(report, protocol)
    if not result.get("ok"):
        raise ModelOptimizationError(
            "unified_holdout_report_invalid",
            "; ".join(str(item) for item in result.get("errors") or []),
        )
    return result


def _relative_path(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path)


def _write_failure_report(
    *,
    output_dir: Path,
    freeze: dict[str, Any],
    error: Exception,
    started_at: str,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "gate_report.json"
    write_json(path, {
        "schema_version": "mat-ai/matcurvs-round2-holdout-gate/v1",
        "created_at": utc_now_iso(),
        "candidate_id": freeze.get("candidate_id"),
        "freeze_digest": freeze.get("freeze_digest"),
        "passed": False,
        "decision": "gate_execution_failed",
        "execution_started_at": started_at,
        "error": {
            "code": getattr(error, "code", type(error).__name__),
            "message": str(error),
        },
        "production": {
            "production_applied": False,
            "production_default_changed": False,
            "release_ready": False,
            "release_manifest_created": False,
        },
    })
    return path


def run_formal_holdout_gate(
    *,
    candidate_freeze_path: Path,
    dataset_dir: Path,
    output_dir: Path | None,
    project_root: Path = ROOT,
    command: str | None = None,
) -> tuple[dict[str, Any], int]:
    """Verify, reserve one execution and run both Holdout arms exactly once."""
    project_root = project_root.resolve()
    freeze = validate_candidate_freeze(read_json(candidate_freeze_path))
    expected_relative = str(
        (freeze.get("gate_contract") or {}).get("expected_output_dir") or ""
    )
    expected_output = (project_root / expected_relative).resolve()
    if not expected_relative or not expected_output.is_relative_to(project_root):
        raise ModelOptimizationError(
            "frozen_output_dir_invalid",
            "candidate freeze has an invalid expected_output_dir",
        )
    selected_output = (
        expected_output if output_dir is None else Path(output_dir).resolve()
    )
    if selected_output != expected_output:
        raise ModelOptimizationError(
            "frozen_output_dir_mismatch",
            "formal Holdout output_dir must match the frozen gate contract",
        )
    if selected_output.exists():
        raise ModelOptimizationError(
            "formal_holdout_output_exists",
            "formal Holdout output directory must not already exist",
        )
    verification = verify_frozen_environment(
        freeze=freeze,
        project_root=project_root,
        dataset_dir=dataset_dir,
    )
    invocation = command or shlex.join(sys.argv)
    ledger, marker = _reserve_one_shot_execution(
        output_dir=selected_output,
        project_root=project_root,
        freeze=freeze,
        command=invocation,
    )
    started_at = str(marker["started_at"])
    started_perf = time.perf_counter()
    try:
        selected_output.mkdir(parents=True, exist_ok=False)
        baseline_dir = selected_output / "baseline"
        candidate_dir = selected_output / "candidate"
        baseline_run_id = "formal_holdout_baseline_v1"
        candidate_run_id = "formal_holdout_short_span_v1"
        baseline_report = run_round2_baseline(
            dataset_dir=dataset_dir.resolve(),
            split="holdout",
            output_dir=baseline_dir,
            run_id=baseline_run_id,
            experimental_rules=[],
            allow_holdout=True,
            quiet=True,
        )
        candidate_report = run_round2_baseline(
            dataset_dir=dataset_dir.resolve(),
            split="holdout",
            output_dir=candidate_dir,
            run_id=candidate_run_id,
            experimental_rules=[ROUND2_RULE_NAME],
            allow_holdout=True,
            quiet=True,
        )
        baseline_records = read_jsonl(
            baseline_dir / "round2_holdout_samples.jsonl"
        )
        candidate_records = read_jsonl(
            candidate_dir / "round2_holdout_samples.jsonl"
        )
        gate = assess_holdout_gate(
            baseline_report=baseline_report,
            candidate_report=candidate_report,
            baseline_records=baseline_records,
            candidate_records=candidate_records,
            freeze=freeze,
        )
        unified_baseline = _unified_evaluation_report(
            arm="baseline",
            report=baseline_report,
            freeze=freeze,
            command=invocation,
        )
        unified_candidate = _unified_evaluation_report(
            arm="short-span-candidate",
            report=candidate_report,
            freeze=freeze,
            command=invocation,
        )
        baseline_validation = _validate_unified_report(unified_baseline)
        candidate_validation = _validate_unified_report(unified_candidate)
        unified_baseline_path = selected_output / "baseline_evaluation_report.json"
        unified_candidate_path = selected_output / "candidate_evaluation_report.json"
        write_json(unified_baseline_path, unified_baseline)
        write_json(unified_candidate_path, unified_candidate)

        artifacts = {
            "baseline_round2_report": _relative_path(
                baseline_dir / "round2_holdout_baseline.json",
                project_root,
            ),
            "baseline_round2_report_sha256": sha256_file(
                baseline_dir / "round2_holdout_baseline.json"
            ),
            "baseline_samples": _relative_path(
                baseline_dir / "round2_holdout_samples.jsonl",
                project_root,
            ),
            "baseline_samples_sha256": sha256_file(
                baseline_dir / "round2_holdout_samples.jsonl"
            ),
            "candidate_round2_report": _relative_path(
                candidate_dir / "round2_holdout_baseline.json",
                project_root,
            ),
            "candidate_round2_report_sha256": sha256_file(
                candidate_dir / "round2_holdout_baseline.json"
            ),
            "candidate_samples": _relative_path(
                candidate_dir / "round2_holdout_samples.jsonl",
                project_root,
            ),
            "candidate_samples_sha256": sha256_file(
                candidate_dir / "round2_holdout_samples.jsonl"
            ),
            "baseline_evaluation_report": _relative_path(
                unified_baseline_path,
                project_root,
            ),
            "baseline_evaluation_report_sha256": sha256_file(unified_baseline_path),
            "candidate_evaluation_report": _relative_path(
                unified_candidate_path,
                project_root,
            ),
            "candidate_evaluation_report_sha256": sha256_file(
                unified_candidate_path
            ),
        }
        gate["execution"] = {
            "one_shot": True,
            "started_at": started_at,
            "completed_at": utc_now_iso(),
            "elapsed_seconds": round(time.perf_counter() - started_perf, 3),
            "ledger": _relative_path(ledger, project_root),
            "output_dir": _relative_path(selected_output, project_root),
            "environment_verification": verification,
        }
        gate["unified_evaluation_reports"] = {
            "baseline_validation": baseline_validation,
            "candidate_validation": candidate_validation,
        }
        gate["artifacts"] = artifacts
        gate_path = selected_output / "gate_report.json"
        write_json(gate_path, gate)
        gate_report_sha256 = sha256_file(gate_path)

        marker.update({
            "status": "completed",
            "completed_at": gate["execution"]["completed_at"],
            "decision": gate["decision"],
            "passed": bool(gate["passed"]),
            "gate_report": _relative_path(gate_path, project_root),
            "gate_report_sha256": gate_report_sha256,
        })
        _update_ledger(ledger, marker)
        return gate, 0 if gate["passed"] else 3
    except Exception as exc:  # noqa: BLE001 - one-shot failure must be recorded
        try:
            failure_path = _write_failure_report(
                output_dir=selected_output,
                freeze=freeze,
                error=exc,
                started_at=started_at,
            )
            marker.update({
                "status": "failed",
                "completed_at": utc_now_iso(),
                "error_code": getattr(exc, "code", type(exc).__name__),
                "error_message": str(exc),
                "gate_report": _relative_path(failure_path, project_root),
            })
            _update_ledger(ledger, marker)
        except Exception:  # pragma: no cover - preserve the original failure
            pass
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-freeze", type=Path, required=True)
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=ROOT / "data/governance/matcurvs_l1_stage4_v1",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()
    command = shlex.join(sys.argv)
    try:
        gate, exit_code = run_formal_holdout_gate(
            candidate_freeze_path=args.candidate_freeze.resolve(),
            dataset_dir=args.dataset_dir.resolve(),
            output_dir=(args.output_dir.resolve() if args.output_dir else None),
            project_root=ROOT,
            command=command,
        )
    except (OSError, ValueError, ModelOptimizationError) as exc:
        code = getattr(exc, "code", "formal_holdout_gate_failed")
        payload = {"ok": False, "error": {"code": code, "message": str(exc)}}
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 2
    if args.as_json:
        print(json.dumps(gate, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        metrics = gate["metrics"]
        print(
            f"decision={gate['decision']} passed={gate['passed']} "
            f"baseline_exact={metrics['baseline']['exact_k_rate']:.4f} "
            f"candidate_exact={metrics['candidate']['exact_k_rate']:.4f} "
            f"baseline_MAE={metrics['baseline']['mean_abs_error']:.4f} "
            f"candidate_MAE={metrics['candidate']['mean_abs_error']:.4f}"
        )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
