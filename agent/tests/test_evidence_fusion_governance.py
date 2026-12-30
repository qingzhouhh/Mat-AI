from __future__ import annotations

from copy import deepcopy
import json
from types import SimpleNamespace

from matcurvs_patch.evidence_ranker import (
    EVIDENCE_FEATURE_NAMES,
    EVIDENCE_FEATURE_VERSION,
)
from matcurvs_patch.model_optimization import evidence_fusion as evidence_fusion_module
from matcurvs_patch.model_optimization.evidence_fusion import (
    EVIDENCE_CANDIDATE_GENERATOR_VERSION,
    audit_evidence_candidate_payload,
    audit_governed_evidence_candidates,
    build_evidence_fusion_availability_report,
)


EXPECTED_GOVERNANCE = {
    "dataset_id": "matcurvs_l1",
    "dataset_version": "stage4-v1",
    "dataset_digest": "a" * 64,
    "sample_manifest_sha256": "b" * 64,
    "holdout_lock_digest": "c" * 64,
    "candidate_generator_version": "candidate-generator-test-v1",
}


def _governed_rows():
    return {
        "train": [
            {
                "sample_id": "train-sample",
                "source_id": "train-source",
                "base_id": "train-base",
                "image_path": "/data/train-image.png",
                "paper_id": "paper-train",
                "image_sha256": "1" * 64,
                "normalized_annotation_sha256": "2" * 64,
            }
        ],
        "val": [
            {
                "sample_id": "val-sample",
                "source_id": "val-source",
                "base_id": "val-base",
                "image_path": "/data/val-image.png",
                "paper_id": "paper-val",
                "image_sha256": "3" * 64,
                "normalized_annotation_sha256": "4" * 64,
            }
        ],
        "holdout": [
            {
                "sample_id": "holdout-sample",
                "source_id": "holdout-source",
                "base_id": "holdout-base",
                "image_path": "/data/holdout-image.png",
                "paper_id": "paper-holdout",
                "image_sha256": "5" * 64,
                "normalized_annotation_sha256": "6" * 64,
            }
        ],
    }


def _candidate() -> dict:
    return {
        "origin": "baseline",
        "index": 0,
        "features": {name: 0.0 for name in EVIDENCE_FEATURE_NAMES},
    }


def _governed_payload(rows) -> dict:
    panels = []
    for split in ("train", "val", "holdout"):
        row = rows[split][0]
        panels.append(
            {
                "sample_id": row["sample_id"],
                "split": split,
                "image_sha256": row["image_sha256"],
                "normalized_annotation_sha256": row[
                    "normalized_annotation_sha256"
                ],
                "status": "ok",
                "candidates": [_candidate(), _candidate()],
            }
        )
    return {
        "schema_version": "materials-agent/evidence-candidates/v1",
        "feature_version": EVIDENCE_FEATURE_VERSION,
        "governance": dict(EXPECTED_GOVERNANCE),
        "panels": panels,
    }


def test_governance_bound_candidates_are_eligible() -> None:
    rows = _governed_rows()
    audit = audit_evidence_candidate_payload(
        _governed_payload(rows),
        rows,
        exclusions=[],
        expected_governance=EXPECTED_GOVERNANCE,
        candidate_dataset_sha256="f" * 64,
    )
    assert audit["eligible_for_training"] is True
    assert audit["eligible_for_holdout_evaluation"] is True
    assert audit["decision"] == "eligible_for_next_stage"
    assert audit["coverage_by_split"]["holdout"]["unaccounted_panels"] == 0
    assert audit["blocking_findings"] == []


def test_legacy_candidates_cannot_claim_holdout_eligibility() -> None:
    rows = _governed_rows()
    legacy = {
        "schema_version": "evidence-candidates-v1",
        "feature_version": EVIDENCE_FEATURE_VERSION,
        "panels": [
            {
                "image_id": "train-base",
                "status": "ok",
                "candidates": [_candidate(), _candidate()],
            }
        ],
    }
    audit = audit_evidence_candidate_payload(
        legacy,
        rows,
        exclusions=[],
        expected_governance=EXPECTED_GOVERNANCE,
    )
    assert audit["eligible_for_training"] is False
    assert audit["decision"] == "retain_baseline"
    assert "candidate_governance_binding_missing_or_mismatch" in audit["blocking_findings"]
    assert "candidate_panel_hash_binding_missing_or_mismatch" in audit["blocking_findings"]
    assert "holdout_candidates_missing" in audit["blocking_findings"]


def test_panel_hash_mismatch_blocks_training_and_evaluation() -> None:
    rows = _governed_rows()
    payload = _governed_payload(rows)
    payload = deepcopy(payload)
    payload["panels"][2]["normalized_annotation_sha256"] = "0" * 64
    audit = audit_evidence_candidate_payload(
        payload,
        rows,
        exclusions=[],
        expected_governance=EXPECTED_GOVERNANCE,
    )
    assert audit["eligible_for_training"] is False
    assert "candidate_panel_hash_binding_missing_or_mismatch" in audit["blocking_findings"]


def test_unaccounted_governed_panel_is_rejected() -> None:
    rows = _governed_rows()
    payload = _governed_payload(rows)
    payload["panels"] = [panel for panel in payload["panels"] if panel["split"] != "val"]
    audit = audit_evidence_candidate_payload(
        payload,
        rows,
        exclusions=[],
        expected_governance=EXPECTED_GOVERNANCE,
    )
    assert audit["eligible_for_training"] is False
    assert audit["coverage_by_split"]["val"]["unaccounted_panels"] == 1
    assert "governed_panels_unaccounted" in audit["blocking_findings"]
    assert "training_split_candidates_missing" in audit["blocking_findings"]


def test_explicit_omission_must_identify_a_governed_sample_in_that_split() -> None:
    rows = _governed_rows()
    payload = _governed_payload(rows)
    payload["panels"] = [panel for panel in payload["panels"] if panel["split"] != "val"]
    payload["governance"]["excluded_samples"] = [
        {
            "split": "val",
            "sample_id": "not-a-governed-sample",
            "reason": "test omission",
        }
    ]
    audit = audit_evidence_candidate_payload(
        payload,
        rows,
        exclusions=[],
        expected_governance=EXPECTED_GOVERNANCE,
    )
    assert audit["eligible_for_training"] is False
    assert audit["explicit_omission_unknown_sample_count"] == 1
    assert audit["coverage_by_split"]["val"]["unaccounted_panels"] == 1
    assert "candidate_explicit_omission_unknown_sample" in audit["blocking_findings"]
    assert "governed_panels_unaccounted" in audit["blocking_findings"]


def test_governed_candidate_audit_uses_fixed_generator_version(
    tmp_path,
    monkeypatch,
) -> None:
    rows = _governed_rows()
    view = SimpleNamespace(
        dataset_id=EXPECTED_GOVERNANCE["dataset_id"],
        dataset_version=EXPECTED_GOVERNANCE["dataset_version"],
        dataset_digest=EXPECTED_GOVERNANCE["dataset_digest"],
        sample_manifest_sha256=EXPECTED_GOVERNANCE["sample_manifest_sha256"],
        holdout_lock_digest=EXPECTED_GOVERNANCE["holdout_lock_digest"],
        exclusions=[],
        records=lambda split: rows[split],
        snapshot=lambda: {
            "dataset_id": EXPECTED_GOVERNANCE["dataset_id"],
            "dataset_version": EXPECTED_GOVERNANCE["dataset_version"],
            "dataset_digest": EXPECTED_GOVERNANCE["dataset_digest"],
            "sample_manifest_sha256": EXPECTED_GOVERNANCE["sample_manifest_sha256"],
            "snapshot_digest": "d" * 64,
            "included_sample_counts_by_split": {split: 1 for split in rows},
            "included_curve_counts_by_split": {split: 2 for split in rows},
            "included_group_counts_by_split": {split: 1 for split in rows},
        },
    )
    monkeypatch.setattr(
        evidence_fusion_module,
        "load_governed_dataset",
        lambda *_args, **_kwargs: view,
    )

    payload = _governed_payload(rows)
    payload["governance"]["candidate_generator_version"] = "self-declared-forged-v99"
    candidate_path = tmp_path / "candidates.json"
    candidate_path.write_text(json.dumps(payload), encoding="utf-8")
    audit, _payload, _snapshot = audit_governed_evidence_candidates(
        tmp_path / "dataset",
        candidate_path,
    )
    binding = audit["governance_binding"]["candidate_generator_version"]
    assert binding["expected"] == EVIDENCE_CANDIDATE_GENERATOR_VERSION
    assert binding["actual"] == "self-declared-forged-v99"
    assert binding["matched"] is False
    assert audit["eligible_for_training"] is False

    payload["governance"]["candidate_generator_version"] = (
        EVIDENCE_CANDIDATE_GENERATOR_VERSION
    )
    candidate_path.write_text(json.dumps(payload), encoding="utf-8")
    audit, _payload, _snapshot = audit_governed_evidence_candidates(
        tmp_path / "dataset",
        candidate_path,
    )
    assert audit["eligible_for_training"] is True
    assert audit["eligible_for_holdout_evaluation"] is True


def test_availability_report_does_not_invent_blocked_metrics() -> None:
    rows = _governed_rows()
    audit = audit_evidence_candidate_payload(
        {"schema_version": "legacy", "feature_version": EVIDENCE_FEATURE_VERSION},
        rows,
        exclusions=[],
        expected_governance=EXPECTED_GOVERNANCE,
    )
    snapshot = {
        "dataset_id": "matcurvs_l1",
        "dataset_version": "stage4-v1",
        "dataset_digest": "a" * 64,
        "sample_manifest_sha256": "b" * 64,
        "snapshot_digest": "d" * 64,
        "included_sample_counts_by_split": {"holdout": 1},
        "included_curve_counts_by_split": {"holdout": 2},
        "included_group_counts_by_split": {"holdout": 1},
    }
    report = build_evidence_fusion_availability_report(
        audit=audit,
        snapshot=snapshot,
        command="evaluate_evidence_fusion.py",
    )
    task = report["tasks"]["evidence_fusion"]
    assert task["status"] == "not_available"
    assert "metrics" not in task
    assert report["availability"]["promotion_decision"] == "retain_baseline"
