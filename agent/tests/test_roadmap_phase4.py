from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from matcurvs_patch.runtime.model_admission import (
    evaluate_candidate_gate,
    evaluate_production_gate,
)
from matcurvs_patch.runtime.phase4_model_admission import (
    FAMILY_DEFINITIONS,
    PHASE4_INPUT_FILES,
    build_phase4_model_admission_view,
    evaluate_admission_state,
    input_fingerprints,
    make_gate,
    verify_weight_file,
)


ROOT = Path(__file__).resolve().parents[2]
PHASE4_DIR = ROOT / "docs/roadmap/phase4"
MATRIX = PHASE4_DIR / "MAT_AI_MODEL_ADMISSION_MATRIX.json"
ACCEPTANCE = PHASE4_DIR / "MAT_AI_PHASE4_ACCEPTANCE.json"
REPORT = PHASE4_DIR / "MAT_AI_PHASE4_REPORT.md"


@pytest.fixture(scope="module")
def phase4_view() -> dict:
    return build_phase4_model_admission_view(
        ROOT,
        generated_at="2026-12-30T00:00:00Z",
        verify_weights=False,
    )


def test_phase4_separates_four_families_and_never_infers_promotion(
    phase4_view: dict,
) -> None:
    assert phase4_view["input_load_errors"] == []
    assert phase4_view["policy"]["second_model_registry_created"] is False
    assert phase4_view["policy"]["second_admission_contract_created"] is False
    assert phase4_view["policy"]["runtime_binding_is_not_scientific_validation"] is True
    assert phase4_view["policy"]["candidate_acceptance_is_not_production_approval"] is True
    assert phase4_view["decision"]["production_promotion_allowed"] is False
    assert phase4_view["decision"]["release_ready"] is False

    families = phase4_view["families"]
    assert set(families) == set(FAMILY_DEFINITIONS) == {
        "rag",
        "matcurvs",
        "bandgap",
        "mlip",
    }
    assert families["rag"]["model_ids"] == [
        "rag-qwen3-embedding-0-6b",
        "rag-bge-reranker-v2-m3",
    ]
    assert len(families["matcurvs"]["model_ids"]) == 6
    assert families["bandgap"]["model_ids"] == [
        "band-gap-rf-model",
        "band-gap-rf-metadata",
    ]
    assert families["mlip"]["model_ids"] == ["mlip-mace-mp-0b3-medium"]

    assert families["rag"]["admission_state"] == "runtime_binding_verified"
    assert families["matcurvs"]["admission_state"] == "runtime_binding_verified"
    assert families["bandgap"]["admission_state"] == "runtime_binding_verified"
    assert families["mlip"]["admission_state"] == "not_registered"
    assert all(family["promotion_allowed"] is False for family in families.values())
    assert all(family["scientifically_evaluated"] is False for family in families.values())

    summary = phase4_view["summary"]
    assert summary["family_count"] == 4
    assert summary["phase4_model_asset_count"] == 11
    assert summary["phase4_registered_asset_count"] == 10
    assert summary["phase4_unregistered_observed_asset_count"] == 1
    assert summary["runtime_verified_family_count"] == 3
    assert summary["dependency_verified_family_count"] == 3
    assert summary["data_ready_family_count"] == 0
    assert summary["scientifically_evaluated_family_count"] == 0
    assert summary["candidate_accepted_family_count"] == 0
    assert summary["production_approved_family_count"] == 0
    assert summary["blocked_family_count"] == 4


def test_phase4_rag_fails_closed_without_human_relevance_gold(
    phase4_view: dict,
) -> None:
    rag = phase4_view["families"]["rag"]
    assert rag["gates"]["runtime"]["passed"] is True
    assert rag["gates"]["dependency"]["passed"] is True
    assert rag["gates"]["data"]["passed"] is False
    assert rag["gates"]["data"]["status"] == "requires_human_review"
    assert "human_relevance_gold_missing" in rag["gates"]["data"]["blocking_reasons"]
    assert "relevance_status:pending_human_review" in rag["gates"]["data"]["blocking_reasons"]
    assert rag["gates"]["scientific"]["passed"] is False
    assert rag["gates"]["candidate"]["passed"] is False
    assert "candidate_retrieval_gate_failed" in rag["gates"]["candidate"]["blocking_reasons"]
    assert "offline_candidate_not_accepted" in rag["gates"]["candidate"]["blocking_reasons"]
    assert rag["gates"]["production"]["passed"] is False
    assert "production_approval_missing" in rag["gates"]["production"]["blocking_reasons"]
    assert rag["details"]["index_gate_passed"] is True
    assert any(
        "production Dense index was not repaired" in text
        for text in rag["epistemic_boundaries"]
    )


def test_phase4_matcurvs_retains_baseline_after_one_shot_holdout_failure(
    phase4_view: dict,
) -> None:
    matcurvs = phase4_view["families"]["matcurvs"]
    assert matcurvs["gates"]["runtime"]["passed"] is True
    assert matcurvs["gates"]["data"]["passed"] is False
    assert matcurvs["gates"]["scientific"]["passed"] is False
    assert matcurvs["gates"]["candidate"]["passed"] is False
    assert matcurvs["details"]["round2_decision"] == "retain_baseline"
    assert matcurvs["details"]["formal_holdout_passed"] is False
    assert "mean_abs_error" in matcurvs["gates"]["candidate"]["details"][
        "failed_checks"
    ]
    assert matcurvs["gates"]["candidate"]["details"]["violations"]
    assert "one_shot_round2_holdout_already_consumed" in matcurvs["gates"]["data"][
        "blocking_reasons"
    ]


def test_phase4_bandgap_is_runtime_ready_but_training_and_science_blocked(
    phase4_view: dict,
) -> None:
    bandgap = phase4_view["families"]["bandgap"]
    assert bandgap["gates"]["runtime"]["passed"] is True
    assert bandgap["gates"]["dependency"]["passed"] is True
    assert bandgap["gates"]["data"]["passed"] is False
    assert bandgap["gates"]["scientific"]["passed"] is False
    assert bandgap["gates"]["training_authorization"]["passed"] is False
    assert bandgap["gates"]["candidate"]["passed"] is False
    assert bandgap["details"]["training_authorized"] is False
    assert bandgap["details"]["accepted_candidate_count"] == 0
    assert bandgap["details"]["structure_model_state"] == "structure_model_blocked"
    assert "explicit_training_authorization_missing" in bandgap["gates"][
        "training_authorization"
    ]["blocking_reasons"]
    assert "independent_evaluation_split_missing" in bandgap["gates"]["data"][
        "blocking_reasons"
    ]


def test_phase4_mlip_is_not_registered_or_promoted_from_file_hash(
    phase4_view: dict,
) -> None:
    mlip = phase4_view["families"]["mlip"]
    asset = phase4_view["asset_checks"]["mlip-mace-mp-0b3-medium"]
    assert asset["registered"] is False
    assert asset["weight_integrity"]["verified"] is False
    assert asset["weight_integrity"]["display_path"] == (
        "models/mlip/mace-mp-0b3-medium.model"
    )
    assert mlip["admission_state"] == "not_registered"
    assert mlip["gates"]["registration"]["passed"] is False
    assert mlip["gates"]["weight_integrity"]["passed"] is False
    assert mlip["gates"]["runtime"]["passed"] is False
    assert mlip["gates"]["dependency"]["passed"] is False
    assert "mace_torch_dependency_missing" in mlip["gates"]["dependency"][
        "blocking_reasons"
    ]
    assert mlip["gates"]["scientific"]["passed"] is False
    assert mlip["gates"]["license"]["passed"] is False
    assert mlip["promotion_allowed"] is False


def test_phase4_evidence_refs_exist_and_never_leak_absolute_paths(
    phase4_view: dict,
) -> None:
    for item in phase4_view["input_fingerprints"]:
        assert item["exists"] is True
        assert len(str(item["sha256"])) == 64
        assert not str(item["path"]).startswith("/")
    for family in phase4_view["families"].values():
        for ref in family["evidence_refs"]:
            assert (ROOT / ref).is_file(), ref
            assert not ref.startswith("/")
        for gate in family["gates"].values():
            for ref in gate["evidence_refs"]:
                assert (ROOT / ref).is_file(), ref
                assert not ref.startswith("/")
    serialized = json.dumps(phase4_view, ensure_ascii=False)
    assert "/root/" not in serialized
    assert "/home/" not in serialized


def test_weight_hash_helper_detects_match_and_tampering(tmp_path: Path) -> None:
    weight = tmp_path / "model.bin"
    weight.write_bytes(b"phase4-weight-fixture")
    import hashlib

    expected = hashlib.sha256(weight.read_bytes()).hexdigest()
    verified = verify_weight_file(
        weight,
        expected,
        expected_bytes=weight.stat().st_size,
        verify=True,
    )
    assert verified["verified"] is True
    assert verified["status"] == "verified"

    weight.write_bytes(b"phase4-weight-tampered")
    tampered = verify_weight_file(weight, expected, verify=True)
    assert tampered["verified"] is False
    assert tampered["status"] == "blocked"
    assert "weight_sha256_mismatch" in tampered["blocking_reasons"]

    unchecked = verify_weight_file(weight, expected, verify=False)
    assert unchecked["verified"] is False
    assert "weight_hash_not_verified_in_this_run" in unchecked["blocking_reasons"]


def test_admission_state_cannot_skip_lower_layers() -> None:
    unauthorised_production = make_gate(True)
    assert evaluate_admission_state({
        "runtime": make_gate(True),
        "scientific": make_gate(True),
        "candidate": make_gate(True),
        "production": unauthorised_production,
    }) == "production_approved"
    assert evaluate_admission_state({
        "scientific": make_gate(True),
        "candidate": make_gate(True),
        "production": make_gate(True),
    }) == "blocked"
    assert evaluate_admission_state({
        "runtime": make_gate(True),
        "scientific": make_gate(True),
        "candidate": make_gate(True),
    }) == "candidate_accepted"
    assert evaluate_admission_state({"runtime": make_gate(True)}) == (
        "runtime_binding_verified"
    )


def test_incomplete_candidate_and_production_approval_fail_closed() -> None:
    partial = {"approver": "reviewer-only"}
    candidate = evaluate_candidate_gate(
        {
            "status": "accepted",
            "approval": partial,
            "evidence_refs": ["docs/test.md"],
        },
        scientific_passed=True,
    )
    assert candidate.passed is False
    assert "candidate_approval_incomplete" in candidate.reasons

    production = evaluate_production_gate(
        {
            "status": "approved",
            "approval": partial,
            "evidence_refs": ["docs/test.md"],
        },
        candidate_passed=True,
    )
    assert production.passed is False
    assert "production_approval_incomplete" in production.reasons


def test_phase4_view_is_read_only_for_all_evidence_inputs() -> None:
    before = input_fingerprints(ROOT, PHASE4_INPUT_FILES)
    build_phase4_model_admission_view(
        ROOT,
        generated_at="2026-12-30T00:00:00Z",
        verify_weights=False,
    )
    after = input_fingerprints(ROOT, PHASE4_INPUT_FILES)
    assert before == after


def test_phase4_generated_artifacts_verify_and_preserve_release_gates() -> None:
    assert MATRIX.is_file()
    assert ACCEPTANCE.is_file()
    assert REPORT.is_file()
    matrix = json.loads(MATRIX.read_text(encoding="utf-8"))
    acceptance = json.loads(ACCEPTANCE.read_text(encoding="utf-8"))
    assert matrix["summary"]["weight_hash_verification_executed"] is True
    assert matrix["summary"]["weight_integrity_verified_asset_count"] == 10
    assert acceptance["phase4_core_complete"] is True
    assert acceptance["phase4_full_complete"] is False
    assert acceptance["roadmap_complete"] is False
    assert acceptance["decision"]["release_ready"] is False
    assert acceptance["decision"]["production_promotion_allowed"] is False
    report = REPORT.read_text(encoding="utf-8")
    assert "Phase 4 全量模型准入完成：`false`" in report
    assert "/root/" not in report and "/home/" not in report


def test_phase4_generator_check_mode_passes() -> None:
    result = subprocess.run(
        [sys.executable, "scripts/build_roadmap_phase4.py", "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr + result.stdout
    assert "ROADMAP_PHASE4_CHECK=passed" in result.stdout
