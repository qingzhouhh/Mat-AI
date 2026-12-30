from __future__ import annotations

import json
from pathlib import Path
import shutil

from matcurvs_patch.model_optimization.bandgap_ablation_generalization import (
    verify_wp10_11_audit,
)
from matcurvs_patch.model_optimization.bandgap_candidate_acceptance import (
    ACCEPTANCE_GATES,
    FINAL_ARTIFACT_FILES,
    verify_wp10_12_audit,
)


ROOT = Path(__file__).resolve().parents[2]
POLICY_DOC = ROOT / "docs/BANDGAP_CANDIDATE_ACCEPTANCE_POLICY.md"


def _latest_audit_dir() -> Path:
    candidates = sorted(
        (
            path
            for path in (ROOT / "docs/audit").glob(
                "wp10_12_candidate_acceptance_*"
            )
            if path.is_dir()
        ),
        key=lambda path: path.name,
    )
    assert candidates, "WP10.12 audit artifacts have not been generated"
    return candidates[-1]


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_candidate_acceptance_fails_closed_and_retains_baseline() -> None:
    audit_dir = _latest_audit_dir()
    acceptance = _read(audit_dir / "WP10_CANDIDATE_ACCEPTANCE.json")
    registry = _read(audit_dir / "WP10_EXPERIMENT_REGISTRY.json")

    assert acceptance["wp10_12_audit_complete"] is True
    assert acceptance["g9_candidate_acceptance_passed"] is False
    assert acceptance["candidate_promoted"] is False
    assert acceptance["decision"] == "retain_baseline"
    assert acceptance["baseline_retained"] is True
    assert acceptance["production_baseline_replaced"] is False
    assert acceptance["release_ready"] is False
    assert acceptance["wp11_release_candidate_allowed"] is False
    assert acceptance["training_authorized"] is False
    assert acceptance["candidate_count"] == 6
    assert acceptance["acceptance_candidate_count"] == 5
    assert acceptance["eligible_candidate_count"] == 0
    assert acceptance["accepted_candidate_count"] == 0
    assert acceptance["selected_candidate"] is None
    assert acceptance["baseline_metric_role"] == (
        "non_independent_historical_diagnostic_only"
    )
    assert registry["decision"] == "retain_baseline"
    assert registry["candidate_promoted"] is False
    assert registry["experiment_count"] == 6
    assert registry["executed_candidate_experiment_count"] == 0
    assert registry["independent_acceptance_experiment_count"] == 0


def test_every_candidate_has_all_ten_gates_and_no_verified_gate() -> None:
    audit_dir = _latest_audit_dir()
    acceptance = _read(audit_dir / "WP10_CANDIDATE_ACCEPTANCE.json")
    expected_gate_ids = {gate_id for gate_id, _ in ACCEPTANCE_GATES}
    candidates = [
        item
        for item in acceptance["assessments"]
        if item["acceptance_candidate"] is True
    ]

    assert len(candidates) == 5
    for candidate in candidates:
        assert {gate["gate_id"] for gate in candidate["gates"]} == expected_gate_ids
        assert len(candidate["gates"]) == 10
        assert all(gate["required"] is True for gate in candidate["gates"])
        assert all(gate["status"] != "verified" for gate in candidate["gates"])
        assert all(gate["blocking_reasons"] for gate in candidate["gates"])
        assert candidate["candidate_accepted"] is False
        assert candidate["promotion_eligible"] is False
        assert candidate["assessment"] == "blocked_retain_baseline"


def test_unexecuted_candidates_have_no_fabricated_metrics() -> None:
    audit_dir = _latest_audit_dir()
    registry = _read(audit_dir / "WP10_EXPERIMENT_REGISTRY.json")

    controlled = [
        item
        for item in registry["experiments"]
        if item["experiment_type"] == "controlled_candidate"
    ]
    assert len(controlled) == 5
    assert all(item["training_executed"] is False for item in controlled)
    assert all(item["evaluation_executed"] is False for item in controlled)
    assert all(item["metrics"] is None for item in controlled)
    assert all(item["run_id"] is None for item in controlled)
    assert all(item["promotion_eligible"] is False for item in controlled)


def test_reports_preserve_independence_and_holdout_boundaries() -> None:
    audit_dir = _latest_audit_dir()
    optimization = (audit_dir / "WP10_MODEL_OPTIMIZATION_REPORT.md").read_text(
        encoding="utf-8"
    )
    ablation = (audit_dir / "WP10_ABLATION_REPORT.md").read_text(encoding="utf-8")
    generalization = (audit_dir / "WP10_GENERALIZATION_REPORT.md").read_text(
        encoding="utf-8"
    )
    policy = POLICY_DOC.read_text(encoding="utf-8")

    assert "retain_baseline" in optimization
    assert "不能作为独立泛化证据" in optimization
    assert "G9 候选验收：**未通过**" in optimization
    assert "消融计划状态" in ablation
    assert "均未执行" in ablation
    assert "没有受治理的 `paper_group_id`" in generalization
    assert "JARVIS OptB88vdW" in generalization
    assert "fail-closed" in policy
    assert "不能自动替换" in policy
    assert "没有独立、授权的人工真值" not in policy


def test_generated_wp10_12_artifacts_verify_and_detect_tampering(
    tmp_path: Path,
) -> None:
    audit_dir = _latest_audit_dir()
    assert {path.name for path in audit_dir.iterdir()} >= {
        *FINAL_ARTIFACT_FILES,
        "WP10_12_ARTIFACT_MANIFEST.json",
        "SHA256SUMS",
    }
    verification = verify_wp10_12_audit(ROOT, audit_dir)
    assert verification["verified"] is True
    assert verification["errors"] == []
    assert verification["artifact_hashes_checked"] == len(FINAL_ARTIFACT_FILES)
    assert verification["decision"] == "retain_baseline"
    assert verification["candidate_promoted"] is False
    assert verification["baseline_retained"] is True
    assert verification["wp11_release_candidate_allowed"] is False

    copied = tmp_path / "wp10_12_copy"
    shutil.copytree(audit_dir, copied)
    target = copied / "WP10_EXPERIMENT_REGISTRY.json"
    target.write_text(target.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    tampered = verify_wp10_12_audit(ROOT, copied)
    assert tampered["verified"] is False
    assert any("sha256 mismatch" in error for error in tampered["errors"])


def test_wp10_11_evidence_remains_verified_and_non_promotional() -> None:
    wp10_11 = _latest_audit_dir().parents[0] / (
        "wp10_11_bandgap_ablation_generalization_20261230T003649Z"
    )
    verification = verify_wp10_11_audit(ROOT, wp10_11)
    assert verification["verified"] is True
    acceptance = _read(wp10_11 / "WP10_11_ACCEPTANCE.json")
    assert acceptance["ready_for_wp10_12_candidate_acceptance"] is False
