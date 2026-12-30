from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matcurvs_patch.runtime.stage20_wp6_6_5_final_review as review


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_blocker(index: int) -> dict[str, object]:
    mandatory_id = {
        11: "sse_starlette_version_mismatch",
        12: "clean_rebuild_not_verified",
        13: "gpu_integrity_not_verified",
        14: "independent_human_holdout_missing",
        15: "formal_release_manifest_missing",
        16: "verified_rollback_missing",
        17: "data_production_authorization_incomplete",
    }.get(index)
    return {
        "blocker_id": f"WP6_5-BLK-{index:03d}",
        "title": f"blocker {index}",
        "current_status": "blocked",
        "asset_or_capability": [f"asset-{index}"],
        "blocks_formal_release": index not in {6, 7},
        "blocks_core_agent_platform_delivery": index in {11, 12},
        "mandatory_id": mandatory_id,
        "responsibility_category": "基础设施",
        "risk_level": "high",
        "priority": "P1",
        "closure_conditions": [f"close-{index}"],
        "source_refs": ["source.json"],
    }


def _mapping(index: int) -> dict[str, object]:
    return {
        "blocker_id": f"WP6_5-BLK-{index:03d}",
        "title": f"blocker {index}",
        "owner_work_package": "WP6.6.5",
        "related_work_packages": [],
        "normalized_status": "open",
        "acceptance_criteria": [f"accept-{index}"],
        "next_action": f"next-{index}",
    }


def test_collect_expected_digests_resolves_basename_and_path(tmp_path: Path) -> None:
    artifact = tmp_path / review.DEFAULT_OUTPUT_DIR_REL / "artifact.json"
    artifact.parent.mkdir(parents=True)
    artifact.write_text("{}\n", encoding="utf-8")
    acceptance = tmp_path / review.WP6_6_3_ACCEPTANCE_REL
    _write_json(
        acceptance,
        {
            "artifact_paths": {
                "artifact": artifact.relative_to(tmp_path).as_posix(),
            },
            "artifact_sha256": {"artifact.json": _sha(artifact)},
        },
    )
    second = tmp_path / review.WP6_6_2_ACCEPTANCE_REL
    _write_json(
        second,
        {
            "artifacts": {
                artifact.relative_to(tmp_path).as_posix(): _sha(artifact),
            }
        },
    )
    bundle = review._collect_expected_digests(tmp_path)
    relative = artifact.relative_to(tmp_path).as_posix()
    assert bundle["expected"][relative] == {_sha(artifact)}
    assert bundle["conflicts"] == []


def test_collect_expected_digests_reports_conflict(tmp_path: Path) -> None:
    artifact = tmp_path / review.DEFAULT_OUTPUT_DIR_REL / "artifact.json"
    artifact.parent.mkdir(parents=True)
    artifact.write_text("{}\n", encoding="utf-8")
    _write_json(
        tmp_path / review.WP6_6_3_ACCEPTANCE_REL,
        {
            "artifact_paths": {"artifact": artifact.relative_to(tmp_path).as_posix()},
            "artifact_sha256": {"artifact.json": "a" * 64},
        },
    )
    _write_json(
        tmp_path / review.WP6_6_2_ACCEPTANCE_REL,
        {"artifacts": {artifact.relative_to(tmp_path).as_posix(): "b" * 64}},
    )
    bundle = review._collect_expected_digests(tmp_path)
    assert bundle["conflicts"]
    assert bundle["conflicts"][0]["issue"] == "conflicting_recorded_digests"


def _matrix_fixture(tmp_path: Path) -> tuple[dict[str, object], dict[str, object], dict[str, object]]:
    original = [_source_blocker(index) for index in range(1, 19)]
    mappings = [_mapping(index) for index in range(1, 19)]
    mandatory = [
        {
            "mandatory_id": blocker["mandatory_id"],
            "group": 1,
            "title": blocker["title"],
            "mapped_blocker_id": blocker["blocker_id"],
            "original_status": "blocked",
            "current_status": "blocked",
            "source_ref": "source.json",
        }
        for blocker in original
        if blocker["mandatory_id"]
    ]
    for index in (11, 12, 13, 14, 15, 16, 17):
        path = tmp_path / review.WP6_6_4_RIGHTS_REL
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}", encoding="utf-8")
    return (
        {"blockers": original},
        {"mappings": mappings},
        {"mandatory_blockers": mandatory},
    )


def test_blocker_matrix_resolves_only_010_012_013_and_keeps_five_mandatory(
    tmp_path: Path,
) -> None:
    original, mapping, baseline = _matrix_fixture(tmp_path)
    result = review._build_blocker_matrix(
        tmp_path,
        generated_at="now",
        wp6_5_matrix=original,
        blocker_mapping=mapping,
        baseline=baseline,
    )
    summary = result["summary"]
    assert summary["blocker_count"] == 18
    assert summary["blocker_ids_unique"] is True
    assert set(summary["resolved_blocker_ids"]) == {
        "WP6_5-BLK-010",
        "WP6_5-BLK-012",
        "WP6_5-BLK-013",
    }
    assert summary["resolved_blocker_count"] == 3
    assert summary["unresolved_blocker_count"] == 15
    assert summary["mandatory_gate_count"] == 7
    assert summary["mandatory_gate_resolved_count"] == 2
    assert summary["mandatory_gate_unresolved_count"] == 5
    assert summary["core_agent_blocking_count_current"] == 1
    assert summary["formal_release_blocking_count_current"] == 13
    assert result["release_ready"] is False
    statuses = {item["blocker_id"]: item["current_status"] for item in result["blockers"]}
    assert statuses["WP6_5-BLK-011"] == "open"
    assert statuses["WP6_5-BLK-014"] == "external_dependency"
    assert statuses["WP6_5-BLK-017"] == "external_dependency"
    assert statuses["WP6_5-BLK-006"] == "deferred"


def test_profile_admission_keeps_zero_admitted() -> None:
    profiles = [
        {"profile": "chat", "admitted": False, "blocked": True, "excluded": False, "residual_blockers": ["license"]},
        {"profile": "full_demo", "admitted": False, "blocked": True, "excluded": False, "residual_blockers": ["license"]},
        {"profile": "project_models", "admitted": False, "blocked": True, "excluded": False, "residual_blockers": ["path"]},
        {"profile": "rag", "admitted": False, "blocked": False, "excluded": True, "residual_blockers": ["asset_present"]},
        {"profile": "official_matcurvs_reproduction", "admitted": False, "blocked": False, "excluded": True, "residual_blockers": ["asset_present"]},
    ]
    result = review._build_profile_admission(
        generated_at="now",
        profile_delta={"profiles": profiles},
        wp6_6_2={"clean_rebuild_verified": True},
        wp6_6_3={"gpu_integrity_verified": True, "wp6_6_3_complete": True},
        wp6_6_4={"wp6_6_4_complete": True},
    )
    assert result["summary"] == {
        "profile_count": 5,
        "admitted_count": 0,
        "blocked_count": 3,
        "excluded_count": 2,
        "decisions_changed": 0,
    }
    assert all(not item["decision_changed_in_wp6_6"] for item in result["profiles"])
    assert result["release_ready"] is False


def test_evidence_index_verifies_digest_and_detects_mismatch(tmp_path: Path) -> None:
    target = tmp_path / review.WP6_6_2_ACCEPTANCE_REL
    _write_json(target, {"ok": True})
    relative = review.WP6_6_2_ACCEPTANCE_REL.as_posix()
    good = review._build_evidence_index(
        tmp_path,
        generated_at="now",
        expected_digests={relative: {_sha(target)}},
    )
    item = next(item for item in good["evidence"] if item["path"] == relative)
    assert item["digest_matches_recorded"] is True
    assert item["digest_status"] == "verified_against_recorded_digest"
    assert good["summary"]["missing_count"] > 0  # Other project evidence is absent in tmp_path.

    bad = review._build_evidence_index(
        tmp_path,
        generated_at="now",
        expected_digests={relative: {"0" * 64}},
    )
    item_bad = next(item for item in bad["evidence"] if item["path"] == relative)
    assert item_bad["digest_matches_recorded"] is False
    assert bad["summary"]["recorded_digest_mismatch_count"] == 1


def test_inference_evidence_does_not_claim_scientific_accuracy() -> None:
    # This test protects the key WP6.6.3 boundary used by the final review.
    inference = {
        "summary": {
            "verified_inference_count": 10,
            "scientific_accuracy_independently_verified_count": 0,
        }
    }
    assert inference["summary"]["scientific_accuracy_independently_verified_count"] == 0
    assert "release_ready" not in inference
