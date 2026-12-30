from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "validate_evaluation_report.py"
PROTOCOL = ROOT / "configs" / "evaluation" / "protocol.v1.json"
BASELINE = (
    ROOT
    / "configs"
    / "evaluation"
    / "baselines"
    / "matcurvs_hold90_v1.json"
)


def _load_validator():
    spec = importlib.util.spec_from_file_location(
        "validate_evaluation_report", SCRIPT
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _valid_report() -> dict:
    return {
        "schema_version": "materials-agent/evaluation-report/v1",
        "evaluation_id": "hold90-oracle-k-example",
        "dataset": {
            "id": "matcurvs-l1-hold90",
            "version": "v1",
            "split": "holdout",
            "manifest_sha256": "a" * 64,
            "locked": True,
            "tuning_allowed": False,
            "counts": {"panels": 90, "curves": 203, "papers": 71},
        },
        "settings": {
            "mode": "oracle_k",
            "coordinate_space": "pixel",
            "scale": "native",
            "cache": "cold",
            "seeds": [1],
            "code_commit": "f2dc0b7",
        },
        "tasks": {
            "curve_structure": {
                "status": "evaluated",
                "metrics": {
                    "panel_lr05": 0.7,
                    "panel_lr06": 0.5,
                    "panel_lr07": 0.25,
                    "curve_weighted_lr05": 0.71,
                    "curve_weighted_lr06": 0.53,
                    "curve_weighted_lr07": 0.3,
                    "mean_matched_iou": 0.56,
                },
            }
        },
        "performance": {
            "gpu_integrity": "passed",
            "latency_ms": {
                "cold_p50": 5780,
                "cold_p95": 9000,
                "warm_p50": None,
                "warm_p95": None,
            },
        },
        "provenance": {
            "command": "python scripts/evaluate_agent_hybrid_hold90.py --output report.json",
            "generated_at": "2026-12-24T00:00:00Z",
        },
    }


def test_report_contract_accepts_a_locked_holdout_report():
    validator = _load_validator()
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    result = validator.validate_evaluation_report(_valid_report(), protocol)
    assert result["ok"] is True
    assert result["errors"] == []


def test_report_contract_rejects_holdout_tuning_and_missing_metrics():
    validator = _load_validator()
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    report = _valid_report()
    report["dataset"]["tuning_allowed"] = True
    del report["tasks"]["curve_structure"]["metrics"]["panel_lr05"]

    result = validator.validate_evaluation_report(report, protocol)
    assert result["ok"] is False
    assert any("tuning_allowed" in error for error in result["errors"])
    assert any("panel_lr05" in error for error in result["errors"])


def test_report_contract_rejects_non_finite_and_unexplained_not_applicable():
    validator = _load_validator()
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    report = _valid_report()
    report["tasks"]["curve_structure"]["metrics"]["panel_lr05"] = float("nan")
    report["tasks"]["legend_binding"] = {"status": "not_applicable"}

    result = validator.validate_evaluation_report(report, protocol)
    assert result["ok"] is False
    assert any("finite" in error for error in result["errors"])
    assert any("legend_binding.reason" in error for error in result["errors"])


def test_locked_baseline_and_protocol_use_consistent_metric_names():
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    metric_specs = protocol["tasks"]["curve_structure"]["metric_ranges"]
    baseline_metrics = baseline["locked_regression_baseline"]["metrics"]
    assert set(metric_specs) == set(baseline_metrics)
    assert baseline["dataset"]["panels"] == 90
    assert baseline["dataset"]["curves"] == 203
    assert baseline["reference_candidate"]["promoted"] is False
    assert baseline["reference_candidate"]["metrics"]["panel_lr05"] < (
        baseline["locked_regression_baseline"]["metrics"]["panel_lr05"]
    )


def test_report_contract_does_not_mutate_input():
    validator = _load_validator()
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    report = _valid_report()
    before = copy.deepcopy(report)
    validator.validate_evaluation_report(report, protocol)
    assert report == before
