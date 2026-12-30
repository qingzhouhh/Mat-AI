from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess

import pytest

from matcurvs_patch.runtime.stage20_release_candidate import run_stage20_wp2_audit
from matcurvs_patch.runtime.stage20_stage8_gate_closure import (
    CURRENT_RELEASE_REPORT_NAME,
    DEFAULT_OUTPUT_DIR_REL,
    EVIDENCE_FUSION_REPORT_NAME,
    REPORT_NAME,
    ROLLBACK_REPORT_NAME,
    Stage20GateClosureError,
    run_stage20_wp3_audit,
    validate_stage8_gate_closure_report,
)


def _run_git(root: Path, *args: str) -> str:
    completed = subprocess.run(
        ["git", *args],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    )
    return completed.stdout.rstrip("\n")


def _write(path: Path, content: str | bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content, encoding="utf-8")


def _write_json(path: Path, payload: object) -> None:
    _write(path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _minimal_project(tmp_path: Path) -> Path:
    root = tmp_path / "project"
    root.mkdir()
    _run_git(root, "init", "-q")
    _run_git(root, "config", "user.name", "WP3 Test")
    _run_git(root, "config", "user.email", "wp3@example.invalid")
    _write(
        root / ".gitignore",
        "/data/\n/models/\n/docs/release/\n",
    )
    _write(root / "LICENSE", "Apache License\nVersion 2.0\n")
    _write(
        root / "config.example.json",
        json.dumps({"agent": {"max_tries": 3}}, indent=2) + "\n",
    )
    _write(root / "agent/api.py", '"""API."""\n')
    _write(root / "agent/tests/test_api.py", "def test_api():\n    assert True\n")
    _write(root / "mcp_servers/literature.py", '"""Literature MCP."""\n')
    _write(root / "deploy/requirements-core.txt", "pytest>=8\n")
    _write_json(
        root / "deploy/mcp_registry.json",
        {
            "version": 1,
            "servers": [
                {
                    "name": "materials-literature",
                    "module": "mcp_servers.literature",
                    "port": 8106,
                    "http_path": "/mcp",
                    "tools": [{"name": "search_literature"}],
                }
            ],
        },
    )
    _write_json(
        root / "configs/data_governance/external_sources.v1.json",
        {"schema_version": "test", "sources": [{"dataset_id": "materials_project"}]},
    )
    _write_json(
        root / "configs/data_governance/external_source_reviews.v1.json",
        {
            "schema_version": "test",
            "sources": [
                {
                    "dataset_id": "materials_project",
                    "dataset_name": "Materials Project",
                    "version": "api-v1",
                    "license": "pending",
                    "review_status": "pending_review",
                    "download_allowed": "allowed_with_conditions",
                    "training_allowed": "pending_review",
                    "evaluation_allowed": "pending_review",
                    "commercial_use": "pending_review",
                    "redistribution": "pending_review",
                }
            ],
        },
    )
    _write_json(
        root / "configs/evaluation/protocol.v1.json",
        {
            "schema_version": "materials-agent/evaluation-protocol/v1",
            "report_schema_version": "materials-agent/evaluation-report/v1",
            "allowed_dataset_splits": ["train", "validation", "holdout"],
            "holdout_rule": {
                "requires_locked_flag": True,
                "requires_manifest_sha256": True,
                "forbids_tuning": True,
            },
            "tasks": {
                "evidence_fusion": {
                    "required_metrics": [
                        "top1_accuracy",
                        "ndcg",
                        "curve_lr05",
                        "curve_lr06",
                        "curve_lr07",
                        "review_rate",
                    ],
                    "metric_ranges": {
                        "top1_accuracy": {"min": 0.0, "max": 1.0},
                        "ndcg": {"min": 0.0, "max": 1.0},
                        "curve_lr05": {"min": 0.0, "max": 1.0},
                        "curve_lr06": {"min": 0.0, "max": 1.0},
                        "curve_lr07": {"min": 0.0, "max": 1.0},
                        "review_rate": {"min": 0.0, "max": 1.0},
                    },
                }
            },
        },
    )

    model_payload = b"fixture-model-weights"
    _write(root / "models/model.pt", model_payload)
    _write_json(
        root / "deploy/model_assets.manifest.json",
        {
            "schema_version": "materials-agent/model-assets/v1",
            "assets": [
                {
                    "id": "chat-model",
                    "role": "chat",
                    "source": {"kind": "fixture", "repository": "fixture/chat"},
                    "paths": ["models/model.pt"],
                    "bytes": len(model_payload),
                    "sha256": _sha256(model_payload),
                    "profiles": ["chat", "full_demo"],
                },
                {
                    "id": "missing-vision",
                    "role": "vision",
                    "source": {"kind": "fixture", "repository": "fixture/vision"},
                    "paths": ["models/missing.pt"],
                    "bytes": 5,
                    "sha256": "b" * 64,
                    "profiles": ["full_demo"],
                },
            ],
        },
    )

    _run_git(root, "add", ".")
    _run_git(root, "commit", "-qm", "fixture")

    raw_payload = b'{"mp":"fixture"}\n'
    _write(root / "data/external/raw/mp/summary.jsonl", raw_payload)
    _write_json(
        root / "data/external/raw/mp/download_manifest.json",
        {
            "file": "data/external/raw/mp/summary.jsonl",
            "sha256": _sha256(raw_payload),
        },
    )
    _write_json(
        root / "data/reports/stage14/stage14_adapter_inventory.json",
        {
            "schema_version": "test",
            "records": [
                {
                    "dataset_id": "materials_project",
                    "adapter": "fixture.adapter",
                    "adapter_verified": True,
                    "license_verified": False,
                    "service_exposure_allowed": False,
                    "science_verified": False,
                    "version": "api-v1",
                    "raw_assets": [
                        {
                            "path": "data/external/raw/mp/summary.jsonl",
                            "exists": True,
                            "bytes": len(raw_payload),
                        }
                    ],
                }
            ],
        },
    )
    _write_json(
        root / "data/governance/matcurvs_l1_stage4_v1/dataset_manifest.json",
        {
            "dataset_version": "stage4-v1",
            "dataset_digest": "a" * 64,
            "source": "matcurvs_l1",
            "source_version": "fixture",
            "split_counts": {"train": 1, "val": 1, "holdout": 1},
            "publication_eligible": False,
        },
    )
    _write_json(
        root / "data/governance/matcurvs_l1_stage4_v1/holdout_lock.json",
        {"holdout_locked": True},
    )
    _write_json(
        root / "data/reports/stage8/evidence_fusion_live_holdout.json",
        {
            "schema_version": "materials-agent/stage8-evidence-fusion/v1",
            "status": "requires_live_dataset",
            "ok": False,
            "eligible_for_holdout_evaluation": False,
            "decision": "retain_baseline",
            "blocking_findings": [
                "candidate_governance_binding_missing_or_mismatch",
                "holdout_candidates_missing",
            ],
        },
    )
    _write_json(
        root / "data/model_optimization_pilot/evidence_fusion_availability_holdout_v1.json",
        {
            "schema_version": "materials-agent/evaluation-report/v1",
            "dataset": {
                "id": "matcurvs_l1",
                "version": "stage4-v1",
                "counts": {"panels": 90, "papers": 72, "curves": 203},
                "manifest_sha256": "a" * 64,
            },
            "availability": {
                "eligible_for_training": False,
                "eligible_for_holdout_evaluation": False,
                "promotion_decision": "retain_baseline",
            },
            "provenance": {
                "candidate_dataset_audit": {
                    "eligible_for_training": False,
                    "eligible_for_holdout_evaluation": False,
                    "decision": "retain_baseline",
                    "coverage_by_split": {
                        "holdout": {
                            "expected_panels": 90,
                            "matched_panels": 0,
                        }
                    },
                }
            },
        },
    )
    _write_json(
        root / "data/reports/stage17/stage17_starrydata2_candidate_evaluation_set.json",
        {
            "schema_version": "mat-ai/stage17-starrydata2-candidate-set/v1",
            "candidate_set": {
                "image_level_evaluation_ready": False,
                "evaluation_role": "numeric_consistency_candidate",
                "label_review_status": "pending",
                "selected_candidates": 100,
                "selected_paper_groups": 100,
            },
            "source": {"dataset_id": "starrydata2"},
            "usage_boundary": "numeric curves only",
        },
    )
    _write_json(
        root / "data/reports/stage8/rollback_validation.json",
        {
            "schema_version": "materials-agent/stage8-rollback/v1",
            "status": "needs_review",
            "ok": False,
            "reason": "official_release_manifest_missing",
            "mode": "plan_only",
        },
    )
    _write_json(
        root / "data/reports/stage19/stage19_rollback_readiness.json",
        {
            "schema_version": "mat-ai/stage19-rollback-readiness/v1",
            "status": "audit_complete_actual_rollback_not_verified",
            "ok": True,
            "actual_rollback_verified": False,
            "fixture_only": True,
            "previous_stable_release": None,
            "blockers": [
                "formal_release_manifest_missing",
                "previous_stable_release_missing",
                "actual_rollback_not_performed",
            ],
        },
    )
    gate_ids = (
        "code_checks",
        "unit_tests",
        "mcp_contract_tests",
        "agent_e2e_tests",
        "model_loading",
        "real_model_inference",
        "data_source_and_permissions",
        "trace",
        "fault_injection",
        "security_scan",
        "release_manifest",
        "rollback_verification",
    )
    _write_json(
        root / "data/reports/stage19/stage19_release_gate_audit.json",
        {
            "schema_version": "mat-ai/stage19-release-gate-audit/v1",
            "status": "audit_complete_release_blocked",
            "ok": True,
            "release_ready": False,
            "gates": [
                {
                    "id": gate_id,
                    "status": "needs_review",
                    "release_bound": False,
                }
                for gate_id in gate_ids
            ],
        },
    )
    _write_json(
        root / "data/reports/stage18/stage18_acceptance.json",
        {
            "schema_version": "test-stage18",
            "status": "verified_with_explicit_boundaries",
            "ok": True,
            "release_ready": False,
        },
    )
    _write_json(
        root / "docs/release/stage20/stage20_baseline_audit.json",
        {
            "schema_version": "mat-ai/stage20-wp0-baseline-audit/v1",
            "status": "wp0_audit_complete",
            "ok": True,
            "release_ready": False,
        },
    )
    _write_json(
        root / "docs/release/stage20/stage20_git_change_inventory.json",
        {
            "schema_version": "mat-ai/stage20-wp1-git-change-inventory/v1",
            "status": "wp1_audit_complete",
            "ok": True,
            "release_ready": False,
        },
    )

    result = run_stage20_wp2_audit(root)
    assert result["ok"] is True
    return root


def test_wp3_keeps_all_stage8_gates_blocked_and_writes_four_outputs(
    tmp_path: Path,
) -> None:
    root = _minimal_project(tmp_path)
    head_before = _run_git(root, "rev-parse", "HEAD")
    staged_before = _run_git(root, "diff", "--cached", "--name-only")

    report = run_stage20_wp3_audit(root)

    assert report["ok"] is True
    assert report["status"] == "wp3_gate_audit_complete_release_blocked"
    assert report["wp3_completed"] is True
    assert report["release_ready"] is False
    assert report["stage8_release_ready"] is False
    assert report["summary"]["gate_count"] == 3
    assert report["summary"]["verified_gate_count"] == 0
    assert report["summary"]["open_gate_ids"] == [
        "current_release_audit",
        "evidence_fusion_live_holdout",
        "rollback_validation",
    ]
    assert _run_git(root, "rev-parse", "HEAD") == head_before
    assert _run_git(root, "diff", "--cached", "--name-only") == staged_before
    assert not (root / "data/release_manifest.json").exists()

    output_dir = root / DEFAULT_OUTPUT_DIR_REL
    for name in (
        CURRENT_RELEASE_REPORT_NAME,
        EVIDENCE_FUSION_REPORT_NAME,
        ROLLBACK_REPORT_NAME,
        REPORT_NAME,
    ):
        assert (output_dir / name).is_file()

    current = report["gates"]["current_release_audit"]
    assert current["status"] == "needs_review"
    assert current["can_close_gate"] is False
    assert current["verified_at"] is None
    assert current["checks"]["candidate_inventory"]["valid"] is True
    assert current["checks"]["source_fingerprint"]["matches_candidate"] is True
    assert "formal_release_manifest_missing" in current["blocking_findings"]
    assert "required_model_fingerprints_incomplete" in current["blocking_findings"]
    assert "historical_verification_not_candidate_bound" in current["blocking_findings"]
    assert "release_eligible_asset_count" in current["checks"]["release_eligibility"]

    evidence = report["gates"]["evidence_fusion_live_holdout"]
    assert evidence["status"] == "requires_live_dataset"
    assert evidence["can_close_gate"] is False
    assert evidence["verified_at"] is None
    assert "independent_holdout_manifest_missing" in evidence["blocking_findings"]
    assert "starrydata2_numeric_curves_not_image_ground_truth" in evidence["blocking_findings"]
    assert evidence["checks"]["matcurvs_locked_holdout_modified_or_used"] is False

    rollback = report["gates"]["rollback_validation"]
    assert rollback["status"] == "needs_review"
    assert rollback["can_close_gate"] is False
    assert rollback["verified_at"] is None
    assert rollback["checks"]["actual_rollback_verified"] is False
    assert "wp4_real_rollback_report_missing" in rollback["blocking_findings"]
    assert "stage19_fixture_is_not_real_rollback" in rollback["blocking_findings"]

    check = validate_stage8_gate_closure_report(report, root=root)
    assert check["ok"] is True
    for name in (
        CURRENT_RELEASE_REPORT_NAME,
        EVIDENCE_FUSION_REPORT_NAME,
        ROLLBACK_REPORT_NAME,
        REPORT_NAME,
    ):
        assert str(root) not in (output_dir / name).read_text(encoding="utf-8")

    with pytest.raises(Stage20GateClosureError, match="stage20_wp3_output_exists"):
        run_stage20_wp3_audit(root)
    rerun = run_stage20_wp3_audit(root, overwrite=True)
    assert rerun["ok"] is True
    assert rerun["release_ready"] is False


def test_wp3_detects_source_drift_after_candidate_snapshot(tmp_path: Path) -> None:
    root = _minimal_project(tmp_path)
    _write(root / "agent/api.py", '"""Changed after candidate."""\n')
    _write(root / "scripts/new_source.py", '"""Added after candidate."""\n')

    report = run_stage20_wp3_audit(root)
    current = report["gates"]["current_release_audit"]
    source = current["checks"]["source_fingerprint"]

    assert current["can_close_gate"] is False
    assert source["matches_candidate"] is False
    assert source["changed_file_count"] >= 1
    assert source["added_file_count"] >= 1
    assert "agent/api.py" in source["changed_paths"]
    assert "scripts/new_source.py" in source["added_paths"]
    assert "source_snapshot_drift" in current["blocking_findings"]
    assert "candidate_inventory_integrity_failed" in current["blocking_findings"]


def test_wp3_handles_missing_candidate_without_claiming_closure(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()
    _run_git(root, "init", "-q")
    _run_git(root, "config", "user.name", "WP3 Test")
    _run_git(root, "config", "user.email", "wp3@example.invalid")
    _write(root / "README.md", "# Fixture\n")
    _run_git(root, "add", ".")
    _run_git(root, "commit", "-qm", "fixture")

    report = run_stage20_wp3_audit(root)

    assert report["ok"] is True
    assert report["release_ready"] is False
    assert report["gates"]["current_release_audit"]["status"] == "needs_review"
    assert "candidate_inventory_missing" in report["gates"][
        "current_release_audit"
    ]["blocking_findings"]
    assert report["gates"]["evidence_fusion_live_holdout"]["can_close_gate"] is False
    assert report["gates"]["rollback_validation"]["can_close_gate"] is False
    assert validate_stage8_gate_closure_report(report, root=root)["ok"] is True


def test_wp3_does_not_trust_unbound_holdout_report_or_matcurvs_substitute(
    tmp_path: Path,
) -> None:
    root = _minimal_project(tmp_path)
    _write_json(
        root / "data/reports/stage20/evidence_fusion_independent_holdout_evaluation.json",
        {
            "schema_version": "materials-agent/evaluation-report/v1",
            "status": "verified",
            "ok": True,
            "dataset": {
                "id": "matcurvs_l1",
                "version": "stage4-v1",
                "split": "holdout",
                "locked": True,
                "tuning_allowed": False,
                "manifest_sha256": "a" * 64,
                "counts": {"panels": 90},
            },
            "tasks": {"evidence_fusion": {"status": "evaluated", "metrics": {}}},
            "sample_predictions": [{"sample_id": "fixture"}],
        },
    )

    report = run_stage20_wp3_audit(root)
    evidence = report["gates"]["evidence_fusion_live_holdout"]

    assert evidence["can_close_gate"] is False
    assert evidence["status"] == "needs_review"
    assert "independent_holdout_manifest_missing" in evidence["blocking_findings"]
    assert "matcurvs_locked_holdout_cannot_substitute" in evidence["blocking_findings"]


def test_wp3_validator_detects_false_gate_closure(tmp_path: Path) -> None:
    root = _minimal_project(tmp_path)
    report = run_stage20_wp3_audit(root)

    tampered = json.loads(json.dumps(report))
    tampered["gates"]["current_release_audit"]["can_close_gate"] = True
    tampered["gates"]["current_release_audit"]["status"] = "verified"
    tampered["gates"]["current_release_audit"]["verified_at"] = "2026-12-28T00:00:00+00:00"
    check = validate_stage8_gate_closure_report(tampered, root=root)
    assert check["ok"] is False
    assert any("cannot close with blocking findings" in item for item in check["errors"])

    absolute = json.loads(json.dumps(report))
    absolute["gates"]["current_release_audit"]["evidence"][0]["path"] = str(
        root / "candidate.json"
    )
    assert validate_stage8_gate_closure_report(absolute, root=root)["ok"] is False
