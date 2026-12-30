from __future__ import annotations

import json
from pathlib import Path
import subprocess

import pytest

from matcurvs_patch.runtime.stage20_baseline_audit import (
    BASELINE_AUDIT_NAME,
    BASELINE_MARKDOWN_NAME,
    EXPECTED_STAGE19_GATE_IDS,
    FILE_INVENTORY_NAME,
    GATE_INVENTORY_NAME,
    Stage20BaselineAuditError,
    run_stage20_wp0_audit,
)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _git(root: Path, *args: str) -> str:
    completed = subprocess.run(
        ["git", *args],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    )
    return completed.stdout.strip()


def _minimal_project(tmp_path: Path) -> Path:
    root = tmp_path / "project"
    root.mkdir()
    (root / "docs").mkdir()
    (root / "scripts").mkdir()
    (root / "docs" / "README.md").write_text(
        "Stage 18 STAGE18_AGENT_E2E_ACCEPTANCE.md\n"
        "Stage 19 STAGE19_RELEASE_GATE_AND_ROLLBACK.md\n",
        encoding="utf-8",
    )
    (root / "scripts" / "README.md").write_text(
        "run_stage18_acceptance.py\nrun_stage19_acceptance.py\n",
        encoding="utf-8",
    )
    (root / "tracked.txt").write_text("initial\n", encoding="utf-8")

    _write_json(
        root / "data/reports/stage8/stage8_acceptance.json",
        {
            "schema_version": "test",
            "status": "needs_review",
            "ok": True,
            "release_ready": False,
            "requirements": [
                {"id": "current_release_audit", "status": "needs_review"},
                {
                    "id": "evidence_fusion_live_holdout",
                    "status": "requires_live_dataset",
                },
                {"id": "rollback_validation", "status": "needs_review"},
            ],
        },
    )
    _write_json(
        root / "data/reports/stage8/current_release_audit.json",
        {
            "schema_version": "test",
            "status": "needs_review",
            "ok": False,
            "generated_at": "2026-12-25T00:00:00+00:00",
            "git": {
                "commit": "0" * 40,
                "working_tree_clean": False,
                "changed_file_count": 1,
            },
            "blocking_findings": [
                "official_release_manifest_missing",
                "working_tree_dirty",
            ],
        },
    )
    _write_json(
        root / "data/reports/stage8/evidence_fusion_live_holdout.json",
        {
            "schema_version": "test",
            "status": "requires_live_dataset",
            "ok": False,
            "generated_at": "2026-12-25T00:00:00+00:00",
            "reason": "independent holdout missing",
            "eligible_for_training": False,
            "eligible_for_holdout_evaluation": False,
            "blocking_findings": ["holdout_candidates_missing"],
            "coverage_by_split": {
                "holdout": {"expected_panels": 10, "matched_panels": 0}
            },
        },
    )
    _write_json(
        root / "data/reports/stage8/rollback_validation.json",
        {
            "schema_version": "test",
            "status": "needs_review",
            "ok": False,
            "generated_at": "2026-12-25T00:00:00+00:00",
            "reason": "official_release_manifest_missing",
            "mode": "plan_only",
            "manifest": None,
        },
    )

    for stage in range(14, 20):
        _write_json(
            root / f"data/reports/stage{stage}/stage{stage}_acceptance.json",
            {
                "schema_version": f"test-stage-{stage}",
                "status": "verified_local_not_release_ready",
                "ok": True,
                "release_ready": False,
                "flags": {"release_ready": False},
                "generated_at": "2026-12-28T00:00:00+00:00",
                "checks": [{"name": "fixture_check", "passed": True}],
                "blockers": [],
            },
        )

    gates = []
    for index, gate_id in enumerate(EXPECTED_STAGE19_GATE_IDS, 1):
        verified = gate_id == "trace"
        gates.append({
            "index": index,
            "id": gate_id,
            "title": gate_id,
            "status": "verified_release_bound" if verified else "needs_review",
            "release_bound": verified,
            "release_blocking": True,
            "evidence": {"fixture": True},
        })
    _write_json(
        root / "data/reports/stage19/stage19_release_gate_audit.json",
        {
            "schema_version": "test",
            "status": "audit_complete_release_blocked",
            "ok": True,
            "release_ready": False,
            "gates": gates,
        },
    )
    _write_json(
        root / "data/reports/stage19/stage19_acceptance.json",
        {
            "schema_version": "test",
            "status": "audit_complete_release_blocked",
            "ok": True,
            "release_ready": False,
            "git": {"dirty_entry_count": 0},
            "release_manifest_discovery": {"formal_manifest_count": 0},
        },
    )

    _git(root, "init")
    _git(root, "config", "user.name", "Stage20 Test")
    _git(root, "config", "user.email", "stage20-test@example.invalid")
    _git(root, "add", ".")
    _git(root, "commit", "-m", "fixture baseline")
    (root / "tracked.txt").write_text("dirty\n", encoding="utf-8")
    (root / "untracked.txt").write_text("new\n", encoding="utf-8")
    return root


def test_wp0_audit_writes_reports_and_keeps_release_closed(tmp_path: Path) -> None:
    root = _minimal_project(tmp_path)
    before_tracked = (root / "tracked.txt").read_bytes()
    before_stage8 = (
        root / "data/reports/stage8/current_release_audit.json"
    ).read_bytes()

    summary = run_stage20_wp0_audit(root)

    assert summary["ok"] is True
    assert summary["status"] == "wp0_audit_complete"
    assert summary["wp0_completed"] is True
    assert summary["release_ready"] is False
    assert summary["working_tree_clean"] is False
    assert summary["stage8_open_gate_count"] == 3
    assert summary["stage19_release_bound_gate_count"] == 1
    assert summary["formal_release_manifest_count"] == 0

    output = root / "docs/release/stage20"
    assert (output / BASELINE_AUDIT_NAME).is_file()
    assert (output / BASELINE_MARKDOWN_NAME).is_file()
    assert (output / FILE_INVENTORY_NAME).is_file()
    assert (output / GATE_INVENTORY_NAME).is_file()

    baseline = json.loads((output / BASELINE_AUDIT_NAME).read_text(encoding="utf-8"))
    file_inventory = json.loads(
        (output / FILE_INVENTORY_NAME).read_text(encoding="utf-8")
    )
    gate_inventory = json.loads(
        (output / GATE_INVENTORY_NAME).read_text(encoding="utf-8")
    )
    markdown = (output / BASELINE_MARKDOWN_NAME).read_text(encoding="utf-8")

    assert baseline["release_ready"] is False
    assert baseline["wp0_completed"] is True
    assert baseline["stage8_gate_summary"]["open_gate_count"] == 3
    assert baseline["stage19_gate_summary"]["verified_release_bound_gate_count"] == 1
    assert baseline["plan_assessment"]["overall"] == "reasonable_with_explicit_blockers"
    assert len(file_inventory["stages"]) == 6
    assert gate_inventory["gate_count"] == 12
    assert gate_inventory["verified_release_bound_gate_count"] == 1
    assert gate_inventory["release_ready"] is False
    assert str(root) not in markdown
    assert "/tmp/" not in markdown
    assert "/root/" not in markdown
    assert (root / "tracked.txt").read_bytes() == before_tracked
    assert (
        root / "data/reports/stage8/current_release_audit.json"
    ).read_bytes() == before_stage8


def test_wp0_audit_requires_explicit_overwrite(tmp_path: Path) -> None:
    root = _minimal_project(tmp_path)
    run_stage20_wp0_audit(root)

    with pytest.raises(Stage20BaselineAuditError, match="stage20_output_exists"):
        run_stage20_wp0_audit(root)

    rerun = run_stage20_wp0_audit(root, overwrite=True)
    assert rerun["ok"] is True
    assert rerun["release_ready"] is False


def test_wp0_audit_records_stage8_and_stage19_staleness(tmp_path: Path) -> None:
    root = _minimal_project(tmp_path)
    run_stage20_wp0_audit(root)

    baseline = json.loads(
        (root / "docs/release/stage20" / BASELINE_AUDIT_NAME).read_text(
            encoding="utf-8"
        )
    )
    discrepancy_ids = {
        item["id"] for item in baseline["historical_discrepancies"]
    }
    assert "stage8_current_release_report_stale" in discrepancy_ids
    assert "stage19_worktree_snapshot_stale" in discrepancy_ids
    assert baseline["mock_dependency_audit"]["production_mock_imports"] == []
