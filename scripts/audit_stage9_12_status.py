#!/usr/bin/env python3
"""Audit Stage 8-12 and MatCurvs implementation status from repository evidence.

The audit is read-only with respect to production code, data, models and
existing reports.  When ``--output`` is supplied it writes only the requested
audit JSON file.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
import re
import subprocess
from typing import Any


ROOT = Path(__file__).resolve().parents[1]

REPORT_PATHS = {
    "stage8_acceptance": "data/reports/stage8/stage8_acceptance.json",
    "stage8_current_release": "data/reports/stage8/current_release_audit.json",
    "stage8_evidence_fusion": "data/reports/stage8/evidence_fusion_live_holdout.json",
    "stage8_rollback": "data/reports/stage8/rollback_validation.json",
    "stage9_acceptance": "data/reports/stage9/stage9_acceptance.json",
    "stage9_2_1_acceptance": "data/reports/stage9_2_1/stage9_2_1_acceptance.json",
    "stage9_2_2_acceptance": "data/reports/stage9_2_2/stage9_2_2_acceptance.json",
    "stage10_acceptance": "data/reports/stage10/stage10_acceptance.json",
    "stage10_task_coverage": "data/reports/stage10/task_coverage.json",
    "stage11_acceptance": "data/reports/stage11/stage11_acceptance.json",
    "stage12_acceptance": "data/reports/stage12/stage12_acceptance.json",
}

DATA_MANIFEST = "data/governance/matcurvs_l1_stage4_v1/dataset_manifest.json"

MATCURVS_MODULES = {
    "panel_detection": {
        "implementation": [
            "matcurvs_patch/lite_engine.py",
            "matcurvs_patch/curve_count_cv.py",
        ],
        "evaluators": [],
    },
    "axes_and_legend": {
        "implementation": [
            "matcurvs_patch/lite_engine.py",
            "matcurvs_patch/plottracer_adapter.py",
            "matcurvs_patch/official_pipeline.py",
        ],
        "evaluators": ["scripts/evaluate_axis_calibration.py"],
    },
    "foreground": {
        "implementation": [
            "matcurvs_patch/foreground_engine.py",
            "matcurvs_patch/model_optimization/foreground.py",
        ],
        "evaluators": ["scripts/evaluate_foreground.py"],
    },
    "instance_separation": {
        "implementation": [
            "matcurvs_patch/precision_engine.py",
            "matcurvs_patch/embedding_model.py",
            "matcurvs_patch/ink_router.py",
            "matcurvs_patch/arbitration/candidate_arbitrator.py",
        ],
        "evaluators": ["scripts/evaluate_embedding_centerline.py"],
    },
    "trajectory_recovery": {
        "implementation": [
            "matcurvs_patch/curve_tracer.py",
            "mcp_servers/curve_tracking_utils.py",
            "matcurvs_patch/model_optimization/tracking.py",
        ],
        "evaluators": [
            "scripts/evaluate_curve_tracking.py",
            "scripts/evaluate_agent_hybrid_hold90.py",
        ],
    },
    "coordinate_calibration": {
        "implementation": [
            "matcurvs_patch/lite_engine.py",
            "matcurvs_patch/characterization_priors.py",
            "matcurvs_patch/model_optimization/axis_calibration.py",
        ],
        "evaluators": ["scripts/evaluate_axis_calibration.py"],
    },
    "quality_and_export": {
        "implementation": [
            "matcurvs_patch/postprocess.py",
            "mcp_servers/matcurvs_tool.py",
            "mcp_servers/curve_overlay_utils.py",
        ],
        "evaluators": ["scripts/validate_evaluation_report.py"],
    },
}


def _read_json(relative_path: str) -> dict[str, Any]:
    path = ROOT / relative_path
    if not path.is_file():
        return {"__missing__": True, "path": relative_path}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object in {relative_path}")
    return payload


def _git_state() -> dict[str, Any]:
    def run(*args: str) -> str:
        completed = subprocess.run(
            ["git", *args],
            cwd=ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        return completed.stdout.strip() if completed.returncode == 0 else ""

    status = run("status", "--porcelain")
    changed = [line for line in status.splitlines() if line.strip()]
    return {
        "head": run("rev-parse", "HEAD") or None,
        "branch": run("branch", "--show-current") or None,
        "working_tree_clean": not changed,
        "changed_file_count": len(changed),
    }


def _requirements(payload: dict[str, Any]) -> list[dict[str, Any]]:
    requirements = payload.get("requirements")
    if not isinstance(requirements, list):
        return []
    return [
        {
            "id": str(item.get("id") or ""),
            "status": str(item.get("status") or "unknown"),
            "detail": _redact_local_paths(item.get("detail")),
        }
        for item in requirements
        if isinstance(item, dict)
    ]


def _redact_local_paths(value: Any) -> Any:
    """Remove machine-local absolute paths copied from acceptance evidence."""
    if isinstance(value, str):
        return re.sub(
            r"(?<![\w])/(?:root|home|mnt|data|tmp)/[^\s,;]+",
            "<local-path>",
            value,
        )
    if isinstance(value, list):
        return [_redact_local_paths(item) for item in value]
    if isinstance(value, dict):
        return {
            str(key): _redact_local_paths(item)
            for key, item in value.items()
        }
    return value


def _pending(requirements: list[dict[str, Any]]) -> list[str]:
    return [
        item["id"]
        for item in requirements
        if item["status"] not in {"verified", "contract_verified"}
    ]


def _stage_summary(payload: dict[str, Any]) -> dict[str, Any]:
    requirements = _requirements(payload)
    summary: dict[str, Any] = {
        "status": payload.get("status"),
        "ok": payload.get("ok"),
        "release_ready": payload.get("release_ready"),
    }
    if requirements:
        summary["requirements"] = requirements
        summary["pending_requirements"] = _pending(requirements)
    if isinstance(payload.get("summary"), dict):
        summary["summary"] = _redact_local_paths(payload["summary"])
    if isinstance(payload.get("blocking_findings"), list):
        summary["blocking_findings"] = _redact_local_paths(
            payload["blocking_findings"]
        )
    return summary


def _module_audit() -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for name, spec in MATCURVS_MODULES.items():
        implementation = list(spec["implementation"])
        evaluators = list(spec["evaluators"])
        payload[name] = {
            "implementation_files_present": all(
                (ROOT / path).is_file() for path in implementation
            ),
            "implementation_files": [
                {"path": path, "present": (ROOT / path).is_file()}
                for path in implementation
            ],
            "evaluator_scripts": [
                {"path": path, "present": (ROOT / path).is_file()}
                for path in evaluators
            ],
        }
    return payload


def build_audit() -> dict[str, Any]:
    reports = {name: _read_json(path) for name, path in REPORT_PATHS.items()}
    manifest = _read_json(DATA_MANIFEST)

    stage8 = reports["stage8_acceptance"]
    stage9 = reports["stage9_acceptance"]
    stage9_2_2 = reports["stage9_2_2_acceptance"]
    stage10 = reports["stage10_acceptance"]
    stage10_coverage = reports["stage10_task_coverage"]
    stage11 = reports["stage11_acceptance"]
    stage12 = reports["stage12_acceptance"]

    task_rows = stage10_coverage.get("tasks") or {}
    stage10_tasks = {
        str(name): {
            "status": row.get("status"),
            "baseline_holdout_evaluated": row.get("baseline_holdout_evaluated"),
            "experiment_record_count": row.get("experiment_record_count"),
            "promotion_decision_count": row.get("promotion_decision_count"),
        }
        for name, row in task_rows.items()
        if isinstance(row, dict)
    }

    stage_release_flags = [
        reports["stage8_acceptance"].get("release_ready"),
        reports["stage9_2_2_acceptance"].get("release_ready"),
        reports["stage10_acceptance"].get("release_ready"),
        reports["stage11_acceptance"].get("release_ready"),
        reports["stage12_acceptance"].get("release_ready"),
    ]

    return {
        "schema_version": "materials-agent/stage9-12-status-audit/v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "scope": "stage8_to_stage12_and_matcurvs_status",
        "read_only_audit": True,
        "release_ready": bool(stage_release_flags)
        and all(flag is True for flag in stage_release_flags),
        "git": _git_state(),
        "data_governance": {
            "manifest_path": DATA_MANIFEST,
            "dataset_version": manifest.get("dataset_version"),
            "dataset_digest": manifest.get("dataset_digest"),
            "sample_count": manifest.get("sample_count"),
            "curve_count": manifest.get("curve_count"),
            "split_counts": manifest.get("split_counts"),
            "holdout_locked": manifest.get("holdout_locked"),
        },
        "stages": {
            "stage8": _stage_summary(stage8),
            "stage9": {
                **_stage_summary(stage9),
                "staging_9_2_2": _stage_summary(stage9_2_2),
            },
            "stage10": {
                **_stage_summary(stage10),
                "tasks": stage10_tasks,
            },
            "stage11": _stage_summary(stage11),
            "stage12": _stage_summary(stage12),
        },
        "matcurvs_modules": _module_audit(),
        "evidence_files": REPORT_PATHS,
        "boundary": (
            "本报告只汇总仓库内现有代码和验收证据，不重新执行 Holdout、训练或模型推理，"
            "也不把契约测试、夹具输出或未执行任务解释为真实科研能力已验证。"
        ),
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="write the audit JSON to this path")
    args = parser.parse_args()

    payload = build_audit()
    if args.output:
        output = args.output if args.output.is_absolute() else ROOT / args.output
        _write_json(output, payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
