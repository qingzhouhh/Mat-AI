from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from matcurvs_patch.data_governance.contracts import stable_sha256
from matcurvs_patch.model_optimization.contracts import MODEL_PROMOTION_DECISION_SCHEMA
from matcurvs_patch.runtime.stage10_acceptance import (
    audit_promotion_decisions,
    run_stage10_acceptance,
)


def _write(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _foreground_report(evaluation_id: str = "eval-fg-holdout") -> dict[str, Any]:
    return {
        "schema_version": "materials-agent/evaluation-report/v1",
        "evaluation_id": evaluation_id,
        "dataset": {
            "id": "matcurvs_l1",
            "version": "stage4-v1",
            "split": "holdout",
            "locked": True,
            "tuning_allowed": False,
            "manifest_sha256": "a" * 64,
            "counts": {"panels": 90, "curves": 203, "papers": 72},
        },
        "settings": {
            "cache": "cold",
            "mode": "not_applicable",
            "coordinate_space": "pixel",
            "scale": "native",
            "image_size": 640,
            "threshold": 0.5,
            "inference_head": "fused",
            "seeds": [0],
        },
        "performance": {
            "gpu_integrity": "passed",
            "latency_ms": {"cold_p95": 100.0},
        },
        "provenance": {
            "command": "pytest stage10 fixture",
            "generated_at": "2026-12-25T00:00:00+00:00",
        },
        "tasks": {
            "foreground": {
                "status": "evaluated",
                "metrics": {
                    "iou": 0.45,
                    "precision": 0.52,
                    "recall": 0.73,
                    "f1": 0.61,
                    "thin_line_recall": 0.77,
                    "background_false_positive": 0.03,
                },
            },
        },
    }


def _baseline_root(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    _write(root / "configs" / "evaluation" / "baselines" / "matcurvs_hold90_v1.json", {
        "schema_version": "materials-agent/matcurvs-hold90-baseline/v1",
        "baseline_id": "fixture-baseline",
        "locked_at": "2026-12-25",
        "dataset": {"id": "matcurvs-l1-hold90", "manifest_sha256": "b" * 64},
        "locked_regression_baseline": {"metrics": {"panel_lr05": 0.7}},
    })
    model_bytes = b"fixture-project-model"
    model_path = root / "models" / "axis.pt"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model_path.write_bytes(model_bytes)
    _write(root / "deploy" / "model_assets.manifest.json", {
        "schema_version": "materials-agent/model-assets/v1",
        "profiles": {"project_models": {}},
        "assets": [{
            "id": "matcurvs-axis-yolo",
            "role": "axis detector",
            "paths": ["models/axis.pt"],
            "bytes": len(model_bytes),
            "sha256": hashlib.sha256(model_bytes).hexdigest(),
            "profiles": ["project_models"],
        }],
    })
    _write(
        root / "data" / "model_optimization_pilot" / "foreground_baseline_holdout_v1.json",
        _foreground_report("baseline-fg"),
    )
    return root


def test_stage10_freezes_existing_baseline_without_modifying_weights_or_holdout(tmp_path: Path) -> None:
    root = _baseline_root(tmp_path)
    protocol = Path(__file__).resolve().parents[2] / "configs" / "evaluation" / "protocol.v1.json"
    report = run_stage10_acceptance(root, verify_model_hashes=True, protocol_path=protocol)
    assert report["production_weights_modified"] is False
    assert report["holdout_modified"] is False
    assert report["ok"] is True
    assert report["status"] == "requires_live_dataset"
    baseline = report["reports"]["baseline_manifest"]
    assert baseline["ok"] is True
    fg = baseline["baseline_reports"]["foreground"]
    assert fg["status"] == "verified"
    assert fg["metrics"]["foreground"]["iou"] == 0.45
    assert baseline["baseline_digest"] == stable_sha256({
        key: value for key, value in baseline.items()
        if key not in {"baseline_digest", "status", "ok"}
    })


def test_promotion_digest_and_evaluation_binding_are_verified(tmp_path: Path) -> None:
    root = _baseline_root(tmp_path)
    core = {
        "schema_version": MODEL_PROMOTION_DECISION_SCHEMA,
        "task": "foreground",
        "decision": "retain_baseline",
        "passed": False,
        "production_promoted": False,
        "candidate_evaluation_id": "candidate-fg",
        "baseline_evaluation_id": "baseline-fg",
        "checks": {"locked_holdout": True},
        "reasons": [{"code": "primary_metric_not_improved", "message": "below gate"}],
        "policy_digest": "c" * 64,
    }
    valid = {**core, "decision_digest": stable_sha256(core)}
    _write(root / "data" / "model_optimization_pilot" / "promotion_valid.json", valid)
    evaluations = [
        {"evaluation_id": "candidate-fg", "path": "candidate.json"},
        {"evaluation_id": "baseline-fg", "path": "baseline.json"},
    ]
    audit = audit_promotion_decisions(root, evaluation_reports=evaluations)
    assert audit["decision_count"] == 1
    assert audit["invalid_decision_count"] == 0
    assert audit["decisions"][0]["digest_ok"] is True
    assert audit["decisions"][0]["semantics_ok"] is True

    tampered = {**valid, "passed": True}
    _write(root / "data" / "model_optimization_pilot" / "promotion_tampered.json", tampered)
    detected = audit_promotion_decisions(root, evaluation_reports=evaluations)
    assert detected["invalid_decision_count"] >= 1
