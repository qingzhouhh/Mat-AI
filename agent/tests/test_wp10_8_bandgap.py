from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from matcurvs_patch.model_optimization.bandgap_optimization import (
    build_chemical_system_group_folds,
    load_bandgap_optimization_contract,
    regression_metrics,
    run_wp10_8_bandgap_optimization,
    verify_wp10_8_bandgap_optimization,
    verify_source_integrity,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def test_wp10_8_contract_is_fail_closed_and_sources_are_pinned() -> None:
    _, config = load_bandgap_optimization_contract(PROJECT_ROOT)

    assert config["scope"]["training_authorized"] is False
    assert config["scope"]["is_new_holdout"] is False
    assert config["training_gate"]["require_explicit_training_authorization"] is True
    assert all(value is False for value in config["claim_boundaries"].values())

    integrity = verify_source_integrity(
        PROJECT_ROOT,
        config["source_integrity"],
    )
    assert integrity["ok"] is True
    assert integrity["checked_count"] == integrity["matched_count"]
    assert all(not str(item["path"]).startswith("/") for item in integrity["files"])


def test_chemical_system_group_folds_are_deterministic_and_do_not_cross_groups() -> None:
    systems = ["A-B", "A-B", "A-C", "B-C", "B-C", "D-E", "D-E", "F-G"]
    targets = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]

    first = build_chemical_system_group_folds(systems, targets, n_folds=3)
    second = build_chemical_system_group_folds(systems, targets, n_folds=3)

    assert first == second
    assert first["group_key"] == "chemical_system"
    assert first["sample_count"] == len(systems)
    assert first["chemical_system_count"] == 5
    assert first["group_overlap_across_folds"] == 0
    assert sum(item["sample_count"] for item in first["folds"]) == len(systems)
    assert len({item["group_digest"] for item in first["folds"]}) == 3


def test_regression_metrics_does_not_invent_r2_for_constant_or_tiny_groups() -> None:
    constant = regression_metrics([1.0, 1.0, 1.0], [0.9, 1.0, 1.1])
    tiny = regression_metrics([0.0, 1.0], [0.1, 0.9])

    assert constant["r2"] is None
    assert constant["r2_status"] == "constant_target"
    assert constant["mae_ev"] == pytest.approx(0.0666667, abs=1e-6)
    assert tiny["r2"] is None
    assert tiny["r2_status"] == "insufficient_samples"


def test_wp10_8_audit_records_real_leakage_and_refuses_new_training(
    tmp_path: Path,
) -> None:
    model_path = PROJECT_ROOT / "models/band_gap_rf.pkl"
    model_before = _sha256(model_path)
    audit_dir = tmp_path / "wp10_8_audit"

    result = run_wp10_8_bandgap_optimization(PROJECT_ROOT, audit_dir)
    verification = verify_wp10_8_bandgap_optimization(PROJECT_ROOT, audit_dir)

    assert result["ok"] is True
    assert verification["ok"] is True
    assert _sha256(model_path) == model_before

    report = json.loads(
        (audit_dir / "WP10_8_BANDGAP_OPTIMIZATION.json").read_text(encoding="utf-8")
    )
    acceptance = json.loads(
        (audit_dir / "WP10_8_ACCEPTANCE.json").read_text(encoding="utf-8")
    )

    assert report["source_integrity"]["ok"] is True
    assert report["leakage_audit"]["overlap_counts"]["exact_formula"][
        "shared_unique_count"
    ] == 1
    assert report["leakage_audit"]["overlap_counts"]["chemical_system"][
        "shared_unique_count"
    ] > 0
    assert report["leakage_audit"]["group_isolated_split"] is False
    assert report["frozen_model"]["metrics"]["metadata_match"] is True
    assert report["frozen_model"]["metrics"]["test"]["mae_ev"] == pytest.approx(
        0.730709, abs=1e-6
    )
    assert report["controls"]["target_range_conflict_count"] == 15
    assert report["controls"]["unsupported_element_row_count"] == 142
    assert report["structure_awareness"]["structure_aware_model"][
        "reliable_structure_join_available"
    ] is False
    assert report["candidate_models"]["candidate_comparison_executed"] is False
    assert report["training_decision"]["new_model_trained"] is False
    assert report["training_decision"]["model_improvement_verified"] is False
    assert report["boundary"]["model_promotion_allowed"] is False
    assert report["boundary"]["release_ready"] is False
    assert report["boundary"]["wp10_9_started"] is False
    assert acceptance["wp10_8_bandgap_optimization_complete"] is True
    assert acceptance["training_executed"] is False

    report_text = (
        audit_dir / "WP10_8_BANDGAP_REPORT.md"
    ).read_text(encoding="utf-8")
    assert "/root/" not in report_text
    assert "/autodl-tmp/" not in report_text

    top_errors_path = audit_dir / "WP10_8_TOP_ERRORS.jsonl"
    top_errors_path.write_text(
        top_errors_path.read_text(encoding="utf-8") + "\n",
        encoding="utf-8",
    )
    tampered = verify_wp10_8_bandgap_optimization(PROJECT_ROOT, audit_dir)
    assert tampered["ok"] is False
    assert any("sha256" in error for error in tampered["errors"])
