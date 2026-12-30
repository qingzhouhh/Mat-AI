from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from matcurvs_patch.runtime import stage20_wp8_release_closure as wp8


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fixture(tmp_path: Path) -> tuple[Path, Path]:
    wp7_dir = tmp_path / "docs/release/stage20/wp7"
    wp6_dir = tmp_path / "docs/release/stage20/wp6_model_dependencies"
    wp7_dir.mkdir(parents=True)
    wp6_dir.mkdir(parents=True)

    candidate_digest = "b" * 64
    evidence_path = wp7_dir / "wp7_source_evidence.json"
    _write_json(evidence_path, {"decision": "demo_ready_with_restrictions"})
    plugins = [
        {
            "blocker_id": "FIX-001",
            "title": "模型路径仍依赖外部符号链接",
            "current_status": "open",
            "priority": "P0",
            "risk_level": "high",
            "owner_work_package": "release_governance_special",
            "responsibility_category": "基础设施",
            "blocks_formal_release": True,
            "blocks_core_agent_platform_delivery": True,
            "asset_or_capability": ["model:fixture"],
            "closure_conditions": ["迁移到批准存储根"],
            "acceptance_criteria": ["路径探针不触发回退"],
            "mandatory_preserved": False,
            "evidence_refs": ["docs/release/stage20/wp7/wp7_source_evidence.json"],
        },
        {
            "blocker_id": "FIX-002",
            "title": "没有独立人工真值 Holdout",
            "current_status": "external_dependency",
            "priority": "P0",
            "risk_level": "high",
            "owner_work_package": "WP6.6.4",
            "responsibility_category": "科学验证",
            "blocks_formal_release": True,
            "blocks_core_agent_platform_delivery": False,
            "asset_or_capability": ["data:fixture"],
            "closure_conditions": ["取得授权并完成独立评估"],
            "acceptance_criteria": ["Holdout 锁定且与训练集隔离"],
            "mandatory_preserved": True,
            "evidence_refs": ["docs/release/stage20/wp7/wp7_source_evidence.json"],
        },
        {
            "blocker_id": "FIX-003",
            "title": "已解除的夹具阻断",
            "current_status": "verified_resolved",
            "priority": "P1",
            "risk_level": "low",
            "owner_work_package": "fixture",
            "responsibility_category": "技术",
            "blocks_formal_release": True,
            "blocks_core_agent_platform_delivery": False,
            "asset_or_capability": ["component:fixture"],
            "closure_conditions": ["已关闭"],
            "acceptance_criteria": ["证据已绑定"],
            "mandatory_preserved": False,
            "evidence_refs": ["docs/release/stage20/wp7/wp7_source_evidence.json"],
        },
        {
            "blocker_id": "FIX-004",
            "title": "可选演示模型缺失",
            "current_status": "deferred",
            "priority": "P2",
            "risk_level": "low",
            "owner_work_package": "fixture",
            "responsibility_category": "模型资产",
            "blocks_formal_release": False,
            "blocks_core_agent_platform_delivery": False,
            "asset_or_capability": ["model:optional"],
            "closure_conditions": ["保持延期"],
            "acceptance_criteria": ["对应 profile 不声明可用"],
            "mandatory_preserved": False,
            "evidence_refs": ["docs/release/stage20/wp7/wp7_source_evidence.json"],
        },
    ]

    candidate = {
        "schema_version": "fixture",
        "candidate_kind": "release_candidate",
        "candidate_id": "rc-fixture",
        "candidate_digest": candidate_digest,
        "official": False,
        "release_manifest": False,
        "release_ready": False,
        "assets": [{"asset_id": "source:fixture"}],
    }
    _write_json(wp7_dir / wp8.WP7_CANDIDATE_MANIFEST_NAME, candidate)
    _write_json(
        wp7_dir / wp8.WP7_ACCEPTANCE_NAME,
        {
            "schema_version": wp8.WP7_ACCEPTANCE_SCHEMA,
            "candidate_id": "rc-fixture",
            "candidate_digest": candidate_digest,
            "status": "demo_ready_with_restrictions",
            "release_ready": False,
            "summary": {
                "candidate_asset_count": 1,
                "wp6_blocker_count": 4,
                "wp6_unresolved_blocker_count": 3,
                "formal_release_blocking_count_current": 2,
                "core_agent_blocking_count_current": 1,
                "stage8_open_gate_ids": ["rollback_validation"],
            },
        },
    )
    _write_json(
        wp7_dir / wp8.WP7_ARTIFACT_MANIFEST_NAME,
        {
            "schema_version": wp8.WP7_ARTIFACT_MANIFEST_SCHEMA,
            "artifact_count": 1,
            "all_artifacts_present": True,
            "missing_count": 0,
            "artifacts": [
                {
                    "artifact_id": "WP7-ART-001",
                    "path": evidence_path.relative_to(tmp_path).as_posix(),
                    "bytes": evidence_path.stat().st_size,
                    "sha256": _sha256(evidence_path),
                }
            ],
        },
    )
    _write_json(
        wp6_dir / wp8.WP6_BLOCKER_MATRIX_NAME,
        {
            "schema_version": "fixture",
            "release_ready": False,
            "summary": {
                "blocker_count": 4,
                "unresolved_blocker_count": 3,
                "formal_release_blocking_count_current": 2,
                "core_agent_blocking_count_current": 1,
                "mandatory_gate_count": 1,
                "resolved_blocker_ids": ["FIX-003"],
            },
            "blockers": plugins,
        },
    )
    _write_json(
        wp6_dir / wp8.WP6_ACCEPTANCE_NAME,
        {"schema_version": "fixture", "release_ready": False},
    )
    return wp7_dir, wp6_dir


def test_build_baseline_preserves_blockers_and_does_not_close_them(tmp_path: Path) -> None:
    wp7_dir, wp6_dir = _fixture(tmp_path)

    baseline, action_plan, _ = wp8.build_wp8_baseline(
        tmp_path,
        wp7_dir=wp7_dir,
        wp6_dir=wp6_dir,
        generated_at="2026-12-29T00:00:00+00:00",
    )

    assert baseline["status"] == "baseline_verified_release_blocked"
    assert baseline["wp8_0_completed"] is True
    assert baseline["release_ready"] is False
    assert baseline["source_validation"]["wp7_artifact_manifest"]["verified_count"] == 1
    assert baseline["baseline_summary"]["source_blocker_count"] == 4
    assert baseline["baseline_summary"]["unresolved_blocker_count"] == 3
    assert baseline["blocker_inventory"]["resolved_blocker_ids"] == ["FIX-003"]
    assert action_plan["summary"]["unresolved_action_count"] == 3
    assert action_plan["summary"]["resolved_preserved_count"] == 1
    assert action_plan["summary"]["closed_by_wp8_count"] == 0
    assert all(item["closed_by_wp8"] is False for item in action_plan["actions"])
    assert all(
        item["status_after_wp8"] == item["current_status"]
        for item in action_plan["actions"]
    )

    by_id = {item["blocker_id"]: item for item in action_plan["actions"]}
    assert by_id["FIX-001"]["wp8_workstream"] == "controlled_engineering"
    assert by_id["FIX-002"]["wp8_workstream"] == "external_scientific_validation"
    assert by_id["FIX-004"]["wp8_workstream"] == "keep_deferred"
    assert by_id["FIX-002"]["approval_recorded"] is False


def test_baseline_rejects_changed_wp7_artifact_digest(tmp_path: Path) -> None:
    wp7_dir, wp6_dir = _fixture(tmp_path)
    evidence_path = wp7_dir / "wp7_source_evidence.json"
    evidence_path.write_text('{"decision":"changed"}\n', encoding="utf-8")

    baseline, _, _ = wp8.build_wp8_baseline(
        tmp_path,
        wp7_dir=wp7_dir,
        wp6_dir=wp6_dir,
    )

    assert baseline["status"] == "invalid_source_state"
    assert baseline["wp8_0_completed"] is False
    assert any(
        item.startswith("artifact_sha256_mismatch:")
        for item in baseline["source_validation"]["errors"]
    )


def test_run_writes_artifacts_and_refuses_overwrite(tmp_path: Path) -> None:
    wp7_dir, wp6_dir = _fixture(tmp_path)

    result = wp8.run_stage20_wp8_baseline(
        root=tmp_path,
        wp7_dir=wp7_dir,
        wp6_dir=wp6_dir,
    )

    output_dir = tmp_path / wp8.DEFAULT_OUTPUT_DIR_REL
    expected = {
        wp8.WP8_BASELINE_JSON_NAME,
        wp8.WP8_ACTION_PLAN_JSON_NAME,
        wp8.WP8_FINAL_REPORT_NAME,
        wp8.WP8_ARTIFACT_MANIFEST_NAME,
    }
    assert {path.name for path in output_dir.iterdir()} == expected
    assert result["ok"] is True
    assert result["release_ready"] is False
    assert result["formal_release_manifest_created"] is False
    assert not (tmp_path / wp8.FORMAL_RELEASE_MANIFEST_REL).exists()

    manifest = json.loads(
        (output_dir / wp8.WP8_ARTIFACT_MANIFEST_NAME).read_text(encoding="utf-8")
    )
    validation = wp8.validate_wp8_artifact_manifest(tmp_path, manifest=manifest)
    assert validation == {"ok": True, "errors": [], "verified_count": 3}

    with pytest.raises(wp8.Stage20WP8ReleaseClosureError, match="wp8_outputs_exist"):
        wp8.run_stage20_wp8_baseline(
            root=tmp_path,
            wp7_dir=wp7_dir,
            wp6_dir=wp6_dir,
        )


def test_candidate_must_remain_non_official(tmp_path: Path) -> None:
    wp7_dir, wp6_dir = _fixture(tmp_path)
    candidate_path = wp7_dir / wp8.WP7_CANDIDATE_MANIFEST_NAME
    candidate = json.loads(candidate_path.read_text(encoding="utf-8"))
    candidate["official"] = True
    _write_json(candidate_path, candidate)

    baseline, _, _ = wp8.build_wp8_baseline(
        tmp_path,
        wp7_dir=wp7_dir,
        wp6_dir=wp6_dir,
    )

    assert baseline["wp8_0_completed"] is False
    assert "candidate_must_be_non_official" in baseline["source_validation"]["errors"]
