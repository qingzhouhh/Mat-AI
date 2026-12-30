from __future__ import annotations

import json
from pathlib import Path
import shutil

from matcurvs_patch.model_optimization.bandgap_ablation_generalization import (
    FINAL_ARTIFACT_FILES,
    verify_wp10_11_audit,
)
from matcurvs_patch.model_optimization.bandgap_data_governance import (
    verify_wp10_9_audit,
)
from matcurvs_patch.model_optimization.bandgap_dual_route_readiness import (
    verify_wp10_10_audit,
)


ROOT = Path(__file__).resolve().parents[2]
WP10_9_DIR = ROOT / (
    "docs/audit/wp10_9_bandgap_data_governance_20261229T192324Z"
)
WP10_10_DIR = ROOT / (
    "docs/audit/wp10_10_bandgap_dual_route_20261230T001131Z"
)
PROTOCOL_DOC = ROOT / "docs/BANDGAP_ABLATION_AND_GENERALIZATION_PROTOCOL.md"


def _latest_audit_dir() -> Path:
    candidates = sorted(
        (
            path
            for path in (ROOT / "docs/audit").glob(
                "wp10_11_bandgap_ablation_generalization_*"
            )
            if path.is_dir()
        ),
        key=lambda path: path.stat().st_mtime,
    )
    assert candidates, "WP10.11 audit artifacts have not been generated"
    return candidates[-1]


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_gate_audit_keeps_training_and_candidates_blocked() -> None:
    audit_dir = _latest_audit_dir()
    gate = _read(audit_dir / "WP10_11_0_GATE_AUDIT.json")
    candidates = _read(audit_dir / "WP10_11_CANDIDATE_REGISTRY.json")
    acceptance = _read(audit_dir / "WP10_11_ACCEPTANCE.json")

    assert gate["historical_evidence_verified"] is True
    assert all(item["exists"] for item in gate["implementation_asset_digests"])
    assert all(len(str(item["sha256"])) == 64 for item in gate["implementation_asset_digests"])
    assert gate["current_baseline_facts"]["training_authorized"] is False
    assert gate["current_baseline_facts"]["training_readiness_state"] == "training_blocked"
    assert gate["ready_for_ablation_execution"] is False
    assert gate["ready_for_generalization_evaluation"] is False
    assert gate["ready_for_candidate_promotion"] is False
    assert gate["blocker_count"] >= 12
    assert candidates["candidate_count"] == 6
    assert candidates["trained_candidate_count"] == 0
    assert candidates["evaluated_candidate_count"] == 0
    assert candidates["promotion_eligible_count"] == 0
    assert candidates["decision"] == "retain_baseline"
    assert candidates["candidate_promoted"] is False
    assert all(item["training_executed"] is False for item in candidates["candidates"])
    assert all(item["evaluation_executed"] is False for item in candidates["candidates"])
    assert all(item["metrics"] is None for item in candidates["candidates"])
    assert all(item["promotion_eligible"] is False for item in candidates["candidates"])
    assert acceptance["training_authorized"] is False
    assert acceptance["ready_for_wp10_12_candidate_acceptance"] is False


def test_ablation_plan_is_preregistered_non_exhaustive_and_unexecuted() -> None:
    audit_dir = _latest_audit_dir()
    plan = _read(audit_dir / "WP10_11_1_ABLATION_PLAN.json")

    assert plan["plan_status"] == "prepared_not_authorized"
    assert plan["frozen_for_execution"] is False
    assert plan["execution_status"] == "blocked"
    assert plan["ablation_executed"] is False
    assert plan["training_authorized"] is False
    assert plan["baseline"]["retain_until_verified_candidate"] is True
    assert len(plan["single_variable_ablations"]) >= 5
    assert all(item["status"] == "blocked" for item in plan["single_variable_ablations"])
    assert plan["non_exhaustive_search_policy"]["exhaustive_grid_search_allowed"] is False
    assert plan["non_exhaustive_search_policy"]["test_set_tuning_allowed"] is False
    assert plan["comparison_data_contract"]["development_split_is_holdout"] is False
    assert plan["comparison_data_contract"]["independent_acceptance_split"] is None
    assert plan["boundary"]["model_training_executed"] is False
    assert plan["boundary"]["hyperparameter_search_executed"] is False


def test_generalization_plan_does_not_claim_hidden_or_cross_source_validation() -> None:
    audit_dir = _latest_audit_dir()
    plan = _read(audit_dir / "WP10_11_2_GENERALIZATION_PLAN.json")
    axes = {item["axis_id"]: item for item in plan["evaluation_axes"]}

    assert plan["generalization_verified"] is False
    assert plan["plan_status"] == "prepared_not_authorized"
    assert plan["execution_status"] == "blocked"
    assert axes["G1_unseen_chemical_systems"]["claim_level"] == (
        "internal_development_only_not_holdout"
    )
    assert axes["G5_cross_paper_generalization"]["claim_level"] == (
        "not_applicable_do_not_fabricate_group_ids"
    )
    assert axes["G6_cross_source_method_transfer"]["status"] == "blocked"
    assert axes["G7_independent_external_generalization"]["status"] == "blocked"
    assert plan["promotion_policy"]["candidate_promoted"] is False
    assert plan["promotion_policy"]["decision"] == "retain_baseline"
    assert plan["promotion_policy"]["production_baseline_replacement_allowed"] is False
    assert "wp10_9_b11_training_authorization_missing" in {
        item["blocker_id"]
        for item in plan["blocked_by"]
        if isinstance(item, dict) and item.get("blocker_id")
    }


def test_protocol_document_preserves_training_and_holdout_boundaries() -> None:
    text = PROTOCOL_DOC.read_text(encoding="utf-8")

    assert "training_authorized=false" in text
    assert "不是独立 Holdout" in text
    assert "retain_baseline" in text
    assert "不得虚构" in text or "不能虚构" in text or "不得虚构分组" in text
    assert "训练授权" in text


def test_generated_wp10_11_artifacts_verify_and_detect_tampering(tmp_path: Path) -> None:
    audit_dir = _latest_audit_dir()
    assert {path.name for path in audit_dir.iterdir()} >= {
        *FINAL_ARTIFACT_FILES,
        "WP10_11_ARTIFACT_MANIFEST.json",
        "SHA256SUMS",
    }
    verification = verify_wp10_11_audit(ROOT, audit_dir)
    assert verification["verified"] is True
    assert verification["errors"] == []
    assert verification["artifact_hashes_checked"] == len(FINAL_ARTIFACT_FILES)
    assert verification["wp10_11_audit_complete"] is True
    assert verification["wp10_11_execution_complete"] is False
    assert verification["ablation_executed"] is False
    assert verification["generalization_verified"] is False
    assert verification["candidate_promoted"] is False
    assert verification["decision"] == "retain_baseline"
    assert verification["training_authorized"] is False
    assert verification["release_ready"] is False

    copied = tmp_path / "wp10_11_copy"
    shutil.copytree(audit_dir, copied)
    target = copied / "WP10_11_1_ABLATION_PLAN.json"
    target.write_text(target.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    tampered = verify_wp10_11_audit(ROOT, copied)
    assert tampered["verified"] is False
    assert any("sha256 mismatch" in error for error in tampered["errors"])


def test_wp10_9_and_wp10_10_historical_evidence_remain_verified() -> None:
    wp10_9 = verify_wp10_9_audit(ROOT, WP10_9_DIR)
    wp10_10 = verify_wp10_10_audit(ROOT, WP10_10_DIR)

    assert wp10_9["verified"] is True
    assert wp10_9["training_authorized"] is False
    assert wp10_9["release_ready"] is False
    assert wp10_10["verified"] is True
    assert wp10_10["training_authorized"] is False
    assert wp10_10["release_ready"] is False
