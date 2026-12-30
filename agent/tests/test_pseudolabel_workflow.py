from __future__ import annotations

import copy
import json
from pathlib import Path
import subprocess
import sys

import pytest

from matcurvs_patch.data_governance.contracts import (
    stable_sha256,
    write_json,
    write_jsonl,
)
from matcurvs_patch.pseudolabels import (
    PseudoLabelError,
    PseudoLabelPolicy,
    arbitrate_candidates,
    build_pseudo_label_version,
    calibrate_policy,
    load_holdout_protection,
    normalize_candidates,
    record_review_decisions,
    rollback_pseudo_label_version,
    validate_pseudo_label_version,
)
from matcurvs_patch.pseudolabels.arbitration import score_candidate
from matcurvs_patch.pseudolabels.policy import VerifiedSource


VERIFIED_SOURCES = (
    VerifiedSource("model_a", "v1"),
    VerifiedSource("model_b", "v1"),
)
ROOT = Path(__file__).resolve().parents[2]


def _candidate(
    sample_id: str,
    *,
    source: str = "model_a",
    task: str = "trajectory",
    prediction: dict | None = None,
    confidence: float = 0.95,
    evidence: dict | None = None,
    split: str = "train",
    group_id: str | None = None,
    hard_failures: list[str] | None = None,
) -> dict:
    if prediction is None:
        prediction = {"curves": [{"bbox": [10, 10, 50, 50]}]}
    if evidence is None:
        evidence = {
            "ink_support": 0.95,
            "geometry_continuity": 0.95,
        }
    return {
        "sample_id": sample_id,
        "task": task,
        "source_model": source,
        "model_version": "v1",
        "prediction": prediction,
        "confidence": confidence,
        "evidence": evidence,
        "hard_failures": list(hard_failures or []),
        "split": split,
        "group_id": group_id or f"group_{sample_id}",
        "paper_id": group_id or f"group_{sample_id}",
    }


def _calibrated_policy() -> PseudoLabelPolicy:
    base = PseudoLabelPolicy(
        policy_id="pilot-policy",
        mode="draft",
        verified_sources=VERIFIED_SOURCES,
    )
    return base.with_calibration(
        accept_threshold=0.90,
        calibration={
            "validation_manifest_sha256": "a" * 64,
            "validation_groups": 10,
            "achieved_precision": 1.0,
            "coverage": 0.9,
        },
    )


def _write_holdout(path: Path, samples: list[str], groups: list[str]) -> None:
    write_json(path, {
        "schema_version": "mat-ai/holdout-lock/v1",
        "locked_sample_ids": samples,
        "locked_group_ids": groups,
    })


def test_candidate_normalization_is_content_addressed_and_preserves_provenance() -> None:
    raw = _candidate("sample_1")

    first = normalize_candidates([raw])
    second = normalize_candidates([copy.deepcopy(raw)])
    duplicates = normalize_candidates([raw, copy.deepcopy(raw)])

    assert first[0]["candidate_id"] == second[0]["candidate_id"]
    assert first[0]["candidate_id"].startswith("cand_")
    assert len(duplicates) == 1
    assert len(duplicates[0]["provenance"]["occurrences"]) == 2


def test_duplicate_candidates_with_conflicting_splits_are_not_silently_merged() -> None:
    train = _candidate("sample_1", split="train", group_id="group_1")
    validation = _candidate("sample_1", split="validation", group_id="group_1")

    rows = normalize_candidates([train, validation])

    assert len(rows) == 1
    assert rows[0]["split"] == "conflict"
    assert "split_conflict_across_duplicates" in rows[0]["validation_issues"]
    decision = arbitrate_candidates(rows, _calibrated_policy())[0]
    assert decision["grade"] == "C"
    assert decision["status"] == "rejected"
    assert "split_conflict" in decision["reasons"]


def test_task_specific_required_evidence_contributes_to_decision_score() -> None:
    candidate = normalize_candidates([
        _candidate(
            "sample_1",
            task="curve_count",
            prediction={"curve_count": 2},
            confidence=0.90,
            evidence={"count_evidence": 0.90},
        )
    ])[0]

    score = score_candidate(candidate, _calibrated_policy())

    assert score["decision_score"] == pytest.approx(0.90)
    assert score["missing_required_evidence"] == []


def test_draft_policy_never_auto_accepts_and_calibrated_consensus_reaches_a() -> None:
    candidates = normalize_candidates([
        _candidate("sample_1", source="model_a"),
        _candidate("sample_1", source="model_b"),
    ])
    draft = PseudoLabelPolicy(
        mode="draft",
        verified_sources=VERIFIED_SOURCES,
    )

    draft_decision = arbitrate_candidates(candidates, draft)[0]
    calibrated_decision = arbitrate_candidates(candidates, _calibrated_policy())[0]

    assert draft_decision["grade"] == "B"
    assert draft_decision["status"] == "needs_review"
    assert "policy_not_calibrated" in draft_decision["reasons"]
    assert calibrated_decision["grade"] == "A"
    assert calibrated_decision["status"] == "auto_accepted"
    assert calibrated_decision["label_use"]["training_eligible"] is True
    assert calibrated_decision["label_use"]["same_round_evaluation_allowed"] is False


@pytest.mark.parametrize(
    ("candidates", "expected_reason"),
    [
        (
            [_candidate("s1", source="model_a")],
            "insufficient_verified_sources",
        ),
        (
            [
                _candidate("s1", source="model_a", prediction={"curve_count": 1}),
                _candidate("s1", source="model_b", prediction={"curve_count": 3}),
            ],
            "curve_count_disagreement",
        ),
        (
            [
                _candidate("s1", source="model_a"),
                _candidate("s1", source="model_b"),
                _candidate(
                    "s1",
                    source="model_a",
                    prediction={"curves": [{"bbox": [20, 20, 80, 70]}]},
                ),
            ],
            "within_source_disagreement",
        ),
        (
            [
                _candidate(
                    "s1",
                    source="model_a",
                    task="curve_count",
                    prediction={"curve_count": 2},
                    evidence={"axis_constraint": 0.95},
                ),
                _candidate(
                    "s1",
                    source="model_b",
                    task="curve_count",
                    prediction={"curve_count": 2},
                    evidence={"axis_constraint": 0.95},
                ),
            ],
            "required_evidence_missing",
        ),
    ],
)
def test_uncertain_candidates_go_to_review_with_explicit_reason(
    candidates: list[dict],
    expected_reason: str,
) -> None:
    normalized = normalize_candidates(candidates)

    decision = arbitrate_candidates(normalized, _calibrated_policy())[0]

    assert decision["grade"] == "B"
    assert decision["status"] == "needs_review"
    assert expected_reason in decision["reasons"]


def test_hard_failures_and_non_train_splits_never_enter_training_export() -> None:
    normalized = normalize_candidates([
        _candidate(
            "failed",
            source="model_a",
            task="curve_count",
            prediction={"curve_count": 1},
            evidence={"count_evidence": 0.95},
            hard_failures=["axis_unresolved"],
        ),
        _candidate(
            "failed",
            source="model_b",
            task="curve_count",
            prediction={"curve_count": 1},
            evidence={"count_evidence": 0.95},
            hard_failures=["axis_unresolved"],
        ),
        _candidate("validation_only", source="model_a", split="validation"),
        _candidate("validation_only", source="model_b", split="validation"),
    ])

    decisions = {
        decision["sample_id"]: decision
        for decision in arbitrate_candidates(normalized, _calibrated_policy())
    }

    assert decisions["failed"]["status"] == "abstained"
    assert decisions["failed"]["grade"] == "C"
    assert decisions["validation_only"]["grade"] == "C"
    assert decisions["validation_only"]["status"] == "rejected"
    assert decisions["validation_only"]["label_use"]["training_eligible"] is False


def test_holdout_lock_overrides_a_train_split_label() -> None:
    candidates = normalize_candidates([
        _candidate("held_sample", source="model_a", split="train"),
        _candidate("held_sample", source="model_b", split="train"),
    ])

    decision = arbitrate_candidates(
        candidates,
        _calibrated_policy(),
        holdout_sample_ids={"held_sample"},
    )[0]

    assert decision["grade"] == "C"
    assert decision["status"] == "rejected"
    assert "holdout_protected" in decision["reasons"]
    assert decision["label_use"]["training_eligible"] is False


def test_alias_sources_with_identical_weights_do_not_count_as_independent() -> None:
    weight_sha256 = "a" * 64
    policy = PseudoLabelPolicy(
        mode="draft",
        verified_sources=(
            VerifiedSource("model_a", "v1", weight_sha256),
            VerifiedSource("model_b", "v1", weight_sha256),
        ),
    )
    candidates = []
    for source in ("model_a", "model_b"):
        row = _candidate("sample_1", source=source)
        row["weight_sha256"] = weight_sha256
        candidates.append(row)

    decision = arbitrate_candidates(
        normalize_candidates(candidates),
        policy.with_calibration(
            accept_threshold=0.90,
            calibration={
                "validation_manifest_sha256": "b" * 64,
                "validation_groups": 10,
                "achieved_precision": 1.0,
                "coverage": 0.9,
            },
        ),
    )[0]

    assert decision["grade"] == "B"
    assert decision["agreement"]["independent_source_count"] == 1
    assert "shared_model_weights" in decision["reasons"]


def test_task_without_required_evidence_profile_cannot_auto_accept() -> None:
    policy = PseudoLabelPolicy(
        mode="draft",
        required_evidence=(("x_axis", ("axis_constraint",)),),
        verified_sources=VERIFIED_SOURCES,
    ).with_calibration(
        accept_threshold=0.90,
        calibration={
            "validation_manifest_sha256": "c" * 64,
            "validation_groups": 10,
            "achieved_precision": 1.0,
            "coverage": 0.9,
        },
    )
    candidates = normalize_candidates([
        _candidate("sample_1", source="model_a", task="trajectory"),
        _candidate("sample_1", source="model_b", task="trajectory"),
    ])

    decision = arbitrate_candidates(candidates, policy)[0]

    assert decision["grade"] == "B"
    assert "required_evidence_profile_missing" in decision["reasons"]


def test_calibration_uses_validation_truth_to_choose_precision_safe_threshold(
    tmp_path: Path,
) -> None:
    candidates: list[dict] = []
    truth: list[dict] = []
    for index in range(10):
        sample_id = f"val_{index:02d}"
        group_id = f"val_group_{index:02d}"
        wrong_low_score = index == 0
        prediction = {"curve_count": 9 if wrong_low_score else 2}
        evidence = {
            "axis_constraint": 0.70 if wrong_low_score else 0.90,
            "count_evidence": 0.70 if wrong_low_score else 0.90,
        }
        confidence = 0.70 if wrong_low_score else 0.90
        for source in ("model_a", "model_b"):
            candidates.append(_candidate(
                sample_id,
                source=source,
                task="curve_count",
                prediction=prediction,
                confidence=confidence,
                evidence=evidence,
                split="validation",
                group_id=group_id,
            ))
        truth.append({
            "sample_id": sample_id,
            "task": "curve_count",
            "split": "validation",
            "group_id": group_id,
            "correct_source_models": [] if wrong_low_score else ["model_a", "model_b"],
        })
    write_jsonl(tmp_path / "validation_candidates.jsonl", candidates)
    write_jsonl(tmp_path / "truth.jsonl", truth)
    base_policy = PseudoLabelPolicy(
        policy_id="calibration-pilot",
        mode="draft",
        verified_sources=VERIFIED_SOURCES,
    )

    calibrated, report = calibrate_policy(
        [tmp_path / "validation_candidates.jsonl"],
        tmp_path / "truth.jsonl",
        base_policy,
        target_precision=0.95,
        min_validation_groups=10,
    )

    assert calibrated.mode == "calibrated"
    assert calibrated.accept_threshold > 0.70
    assert report["result"]["achieved_precision"] == 1.0
    assert report["result"]["accepted_groups"] == 9
    assert report["result"]["threshold_kind"] == "decision_score_not_probability"


def test_calibration_rejects_non_validation_and_holdout_truth(tmp_path: Path) -> None:
    candidate_path = tmp_path / "validation_candidates.jsonl"
    write_jsonl(candidate_path, [
        _candidate(
            "val_1",
            task="curve_count",
            prediction={"curve_count": 2},
            evidence={"count_evidence": 0.95},
            split="validation",
        )
    ])
    truth_path = tmp_path / "truth.jsonl"
    write_jsonl(truth_path, [{
        "sample_id": "val_1",
        "task": "curve_count",
        "split": "train",
        "group_id": "group_val_1",
        "correct_source_models": ["model_a"],
    }])
    base_policy = PseudoLabelPolicy(verified_sources=VERIFIED_SOURCES)

    with pytest.raises(PseudoLabelError) as exc_info:
        calibrate_policy(
            [candidate_path],
            truth_path,
            base_policy,
            min_validation_groups=1,
        )
    assert exc_info.value.code == "calibration_split_invalid"

    write_jsonl(truth_path, [{
        "sample_id": "val_1",
        "task": "curve_count",
        "split": "validation",
        "group_id": "group_val_1",
        "correct_source_models": ["model_a"],
    }])
    with pytest.raises(PseudoLabelError) as exc_info:
        calibrate_policy(
            [candidate_path],
            truth_path,
            base_policy,
            min_validation_groups=1,
            holdout_group_ids={"group_val_1"},
        )
    assert exc_info.value.code == "calibration_holdout_detected"


def test_version_build_review_validation_and_rollback(tmp_path: Path) -> None:
    candidates = [
        _candidate("auto", source="model_a"),
        _candidate("auto", source="model_b"),
        _candidate("review", source="model_a"),
        _candidate(
            "conflict",
            source="model_a",
            task="curve_count",
            prediction={"curve_count": 1},
            evidence={"count_evidence": 0.95},
        ),
        _candidate(
            "conflict",
            source="model_b",
            task="curve_count",
            prediction={"curve_count": 3},
            evidence={"count_evidence": 0.95},
        ),
        _candidate("held", source="model_a"),
        _candidate("held", source="model_b"),
        _candidate(
            "failed",
            source="model_a",
            hard_failures=["broken_trace"],
        ),
        _candidate(
            "failed",
            source="model_b",
            hard_failures=["broken_trace"],
        ),
    ]
    candidate_path = tmp_path / "train_candidates.jsonl"
    holdout_path = tmp_path / "holdout.json"
    write_jsonl(candidate_path, candidates)
    _write_holdout(holdout_path, ["held"], ["group_held"])
    root = tmp_path / "pseudo_labels"

    built = build_pseudo_label_version(
        root,
        [candidate_path],
        _calibrated_policy(),
        holdout_paths=[holdout_path],
        created_at="2026-12-24T00:00:00Z",
    )

    assert built["grade_counts"] == {"A": 1, "B": 2, "C": 2}
    assert built["training_eligible_count"] == 1
    validation = validate_pseudo_label_version(root)
    assert validation["ok"] is True
    assert validation["checked"]["training_eligible"] == 1

    reviews = [
        {
            "sample_id": "review",
            "task": "trajectory",
            "decision": "accept",
            "reviewer": "reviewer_1",
            "notes": "waveform accepts the single-source trace",
            "created_at": "2026-12-24T01:00:00Z",
        },
        {
            "sample_id": "auto",
            "task": "trajectory",
            "decision": "reject",
            "reviewer": "reviewer_1",
            "notes": "manual rejection for workflow verification",
            "created_at": "2026-12-24T01:01:00Z",
        },
        {
            "sample_id": "conflict",
            "task": "curve_count",
            "decision": "request_changes",
            "reviewer": "reviewer_2",
            "created_at": "2026-12-24T01:02:00Z",
        },
    ]
    reviewed = record_review_decisions(
        root,
        built["version_id"],
        reviews,
    )
    duplicate = record_review_decisions(
        root,
        built["version_id"],
        reviews,
    )

    assert reviewed["added_events"] == 3
    assert duplicate["added_events"] == 0
    assert duplicate["skipped_duplicate_events"] == 3
    assert reviewed["training_eligible_count"] == 1
    assert reviewed["effective_status_counts"] == {
        "human_approved": 1,
        "needs_review": 1,
        "rejected": 2,
        "abstained": 1,
    }
    export_rows = [
        json.loads(line)
        for line in (
            root / "versions" / built["version_id"] / "training_export.jsonl"
        ).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [row["sample_id"] for row in export_rows] == ["review"]
    assert export_rows[0]["review_status"] == "human_approved"
    assert validate_pseudo_label_version(root)["ok"] is True

    second = build_pseudo_label_version(
        root,
        [candidate_path],
        PseudoLabelPolicy(mode="draft", verified_sources=VERIFIED_SOURCES),
        holdout_paths=[holdout_path],
        created_at="2026-12-24T02:00:00Z",
    )
    assert second["version_id"] != built["version_id"]
    assert validate_pseudo_label_version(root)["checked"]["active_version"] == second["version_id"]

    rolled_back = rollback_pseudo_label_version(
        root,
        built["version_id"],
        reason="restore reviewed version",
        created_at="2026-12-24T03:00:00Z",
    )
    assert rolled_back["changed"] is True
    assert rolled_back["active_version"] == built["version_id"]
    assert validate_pseudo_label_version(root)["ok"] is True


def test_build_requires_locked_holdout_and_detects_tampering(tmp_path: Path) -> None:
    candidate_path = tmp_path / "train_candidates.jsonl"
    write_jsonl(candidate_path, [_candidate("auto", source="model_a")])
    root = tmp_path / "pseudo_labels"

    with pytest.raises(PseudoLabelError) as exc_info:
        build_pseudo_label_version(root, [candidate_path], _calibrated_policy())
    assert exc_info.value.code == "holdout_lock_required"

    holdout_path = tmp_path / "holdout.json"
    _write_holdout(holdout_path, ["held"], [])
    built = build_pseudo_label_version(
        root,
        [candidate_path],
        _calibrated_policy(),
        holdout_paths=[holdout_path],
    )
    version_dir = root / "versions" / built["version_id"]
    decision_path = version_dir / "decision_manifest.jsonl"
    decision_rows = [json.loads(line) for line in decision_path.read_text().splitlines()]
    decision_rows[0]["grade"] = "A"
    write_jsonl(decision_path, decision_rows)

    validation = validate_pseudo_label_version(root)

    assert validation["ok"] is False
    codes = {error["code"] for error in validation["errors"]}
    assert "decision_manifest_not_deterministic" in codes
    assert "artifact_hash_mismatch" in codes


def test_holdout_lock_digest_is_verified(tmp_path: Path) -> None:
    path = tmp_path / "holdout.json"
    core = {
        "schema_version": "mat-ai/holdout-lock/v1",
        "locked_sample_ids": ["held"],
        "locked_group_ids": [],
    }
    payload = {**core, "lock_digest": stable_sha256(core)}
    write_json(path, payload)
    samples, _groups, _sources = load_holdout_protection([path])
    assert samples == {"held"}

    payload["locked_sample_ids"] = ["tampered"]
    write_json(path, payload)
    with pytest.raises(PseudoLabelError) as exc_info:
        load_holdout_protection([path])
    assert exc_info.value.code == "holdout_lock_digest_mismatch"


def test_build_rejects_holdout_rows_even_if_source_marks_them_train(tmp_path: Path) -> None:
    candidate_path = tmp_path / "train_candidates.jsonl"
    holdout_path = tmp_path / "holdout.json"
    write_jsonl(candidate_path, [
        _candidate("held", source="model_a", split="train", group_id="held_group"),
        _candidate("held", source="model_b", split="train", group_id="held_group"),
    ])
    _write_holdout(holdout_path, [], ["held_group"])
    root = tmp_path / "pseudo_labels"

    built = build_pseudo_label_version(
        root,
        [candidate_path],
        _calibrated_policy(),
        holdout_paths=[holdout_path],
    )

    assert built["grade_counts"] == {"C": 1}
    assert built["training_eligible_count"] == 0
    decision = json.loads(
        (root / "versions" / built["version_id"] / "decision_manifest.jsonl")
        .read_text(encoding="utf-8")
        .strip()
    )
    assert "holdout_protected" in decision["reasons"]


def _run_pseudo_script(script: str, *args: str) -> dict:
    completed = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / script), *args, "--json"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout
    return json.loads(completed.stdout)


def test_cli_runs_calibration_build_review_validation_and_rollback(tmp_path: Path) -> None:
    examples = ROOT / "examples" / "pseudo_labels"
    pilot = tmp_path / "pilot"
    calibrated = _run_pseudo_script(
        "calibrate_pseudo_label_policy.py",
        "--candidates",
        str(examples / "validation_candidates.jsonl"),
        "--truth",
        str(examples / "validation_truth.jsonl"),
        "--base-policy",
        str(ROOT / "configs" / "pseudolabels" / "pilot_policy.json"),
        "--holdout",
        str(examples / "holdout_lock.json"),
        "--output-policy",
        str(pilot / "calibrated_policy.json"),
        "--report",
        str(pilot / "calibration_report.json"),
        "--min-validation-groups",
        "10",
    )
    assert calibrated["ok"] is True
    assert calibrated["accept_threshold"] == pytest.approx(0.95)

    first = _run_pseudo_script(
        "build_pseudo_label_version.py",
        "--root",
        str(pilot / "registry"),
        "--candidates",
        str(examples / "train_candidates.jsonl"),
        "--policy",
        str(pilot / "calibrated_policy.json"),
        "--holdout",
        str(examples / "holdout_lock.json"),
        "--version-id",
        "pseudo_v1",
    )
    assert first["grade_counts"] == {"A": 1, "B": 3, "C": 2}

    reviewed = _run_pseudo_script(
        "review_pseudo_labels.py",
        "--root",
        str(pilot / "registry"),
        "--version",
        "pseudo_v1",
        "--review",
        str(examples / "review_events.json"),
    )
    assert reviewed["added_events"] == 3

    validated = _run_pseudo_script(
        "validate_pseudo_label_version.py",
        "--root",
        str(pilot / "registry"),
        "--version",
        "pseudo_v1",
    )
    assert validated["ok"] is True
    assert validated["checked"]["training_eligible"] == 1

    second = _run_pseudo_script(
        "build_pseudo_label_version.py",
        "--root",
        str(pilot / "registry"),
        "--candidates",
        str(examples / "train_candidates.jsonl"),
        "--policy",
        str(ROOT / "configs" / "pseudolabels" / "pilot_policy.json"),
        "--holdout",
        str(examples / "holdout_lock.json"),
        "--version-id",
        "pseudo_v2",
    )
    assert second["policy_mode"] == "draft"

    rolled_back = _run_pseudo_script(
        "rollback_pseudo_label_version.py",
        "--root",
        str(pilot / "registry"),
        "--version",
        "pseudo_v1",
        "--reason",
        "pilot rollback check",
    )
    assert rolled_back["active_version"] == "pseudo_v1"
    assert rolled_back["validation"]["checked"]["active_version"] == "pseudo_v1"
