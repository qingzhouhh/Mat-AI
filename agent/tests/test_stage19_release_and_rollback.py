from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path
import subprocess
from typing import Any

from pymatgen.core import Lattice, Structure
from sklearn.dummy import DummyRegressor

import matcurvs_patch.runtime.stage19_acceptance as stage19


def _write_json(path: Path, payload: Any) -> None:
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


def _init_git_repo(root: Path) -> None:
    _git(root, "init")
    _git(root, "config", "user.name", "Stage 19 Test")
    _git(root, "config", "user.email", "stage19-test@example.invalid")
    _git(root, "add", ".")
    _git(root, "commit", "-m", "stage19 fixture base")


def _write_model_project(root: Path) -> Path:
    model_dir = root / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    model = DummyRegressor(strategy="constant", constant=1.25)
    model.fit([[0.0]], [1.25])
    model_path = model_dir / "band_gap_rf.pkl"
    with model_path.open("wb") as handle:
        pickle.dump(model, handle)
    _write_json(
        model_dir / "band_gap_meta.json",
        {
            "model": "fixture-random-forest",
            "target": "band_gap",
            "unit": "eV",
            "source": "stage19-test-fixture",
            "test_r2": 0.5,
            "test_mae": 0.25,
        },
    )
    model_sha = hashlib.sha256(model_path.read_bytes()).hexdigest()
    _write_json(
        root / "deploy" / "model_assets.manifest.json",
        {
            "schema_version": "materials-agent/model-assets/v1",
            "assets": [
                {
                    "id": "fixture-bandgap",
                    "role": "fixture model",
                    "paths": ["models/band_gap_rf.pkl"],
                    "sha256": model_sha,
                }
            ],
        },
    )

    positions = [
        [0.0, 0.0, 0.0],
        [0.0, 0.5, 0.5],
        [0.5, 0.0, 0.5],
        [0.5, 0.5, 0.0],
        [0.25, 0.25, 0.25],
        [0.25, 0.75, 0.75],
        [0.75, 0.25, 0.75],
        [0.75, 0.75, 0.25],
    ]
    structure = Structure(Lattice.cubic(5.431), ["Si"] * 8, positions)
    structure_path = root / "data" / "structures" / "cif" / "si_diamond.cif"
    structure_path.parent.mkdir(parents=True, exist_ok=True)
    structure_path.write_text(structure.to(fmt="cif"), encoding="utf-8")

    for relative in (
        "matcurvs_patch/runtime/model_registry.py",
        "matcurvs_patch/runtime/model_runtime.py",
        "matcurvs_patch/runtime/model_serving.py",
    ):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\"\"\"fixture module\"\"\"\n", encoding="utf-8")
    return root


def _write_stage8_reports(root: Path) -> None:
    stage8_dir = root / "data" / "reports" / "stage8"
    _write_json(
        stage8_dir / "stage8_acceptance.json",
        {
            "schema_version": "materials-agent/stage8-environment-acceptance/v1",
            "status": "needs_review",
            "ok": True,
            "release_ready": False,
            "requirements": [
                {"id": "current_release_audit", "status": "needs_review"},
                {"id": "real_multi_page_pdf", "status": "verified"},
                {
                    "id": "evidence_fusion_live_holdout",
                    "status": "requires_live_dataset",
                },
                {
                    "id": "live_model_assets_and_inference",
                    "status": "verified",
                },
                {"id": "rollback_validation", "status": "needs_review"},
            ],
        },
    )
    _write_json(
        stage8_dir / "current_release_audit.json",
        {
            "schema_version": "materials-agent/stage8-release-audit/v1",
            "status": "needs_review",
            "ok": False,
            "release_ready": False,
        },
    )
    _write_json(
        stage8_dir / "evidence_fusion_live_holdout.json",
        {
            "schema_version": "mat-ai/evidence-fusion-holdout/v1",
            "status": "requires_live_dataset",
            "ok": False,
        },
    )
    _write_json(
        stage8_dir / "live_model_acceptance.json",
        {
            "status": "verified",
            "ok": True,
            "all_loaded": True,
            "model_count": 1,
        },
    )
    _write_json(
        stage8_dir / "trace_and_fault_injection.json",
        {"status": "verified", "ok": True},
    )
    _write_json(
        stage8_dir / "rollback_validation.json",
        {
            "schema_version": "materials-agent/stage8-rollback/v1",
            "status": "needs_review",
            "ok": False,
        },
    )


def _write_stage_reports(root: Path) -> None:
    _write_stage8_reports(root)
    _write_json(
        root / "data" / "reports" / "stage7" / "stage7_acceptance.json",
        {
            "status": "verified",
            "ok": True,
            "release_ready": False,
        },
    )
    _write_json(
        root / "data" / "reports" / "stage14" / "stage14_acceptance.json",
        {
            "status": "verified_with_access_boundary",
            "ok": True,
            "release_ready": False,
        },
    )
    _write_json(
        root / "data" / "reports" / "stage18" / "stage18_acceptance.json",
        {
            "status": "verified_with_explicit_boundaries",
            "ok": True,
            "release_ready": False,
            "acceptance_levels": {
                "seven_e2e_behavior_verified": True,
                "trace_persistence_and_replay_verified": True,
            },
        },
    )
    servers = []
    for index in range(7):
        tools = [f"fixture_tool_{index}_{item}" for item in range(7 if index < 2 else 6)]
        servers.append({"name": f"fixture-server-{index}", "tools": tools})
    _write_json(
        root / "deploy" / "mcp_registry.json",
        {"version": 1, "servers": servers},
    )


def test_report_sanitization_removes_workspace_and_temp_prefixes(
    tmp_path: Path,
) -> None:
    root = tmp_path / "project_root"
    payload = {
        "project_path": str(root / "data" / "result.json"),
        "nested": [str(root / "models" / "model.pt"), "/tmp/cache/curve.csv"],
    }

    clean = stage19.sanitize_report_value(payload, root=root)
    rendered = str(clean)

    assert str(root) not in rendered
    assert "/root/" not in rendered
    assert "/tmp/" not in rendered
    assert clean["project_path"] == "<project>/data/result.json"
    assert clean["nested"][1] == "<temp>/cache/curve.csv"


def test_stage8_release_gate_retains_three_pending_requirements(
    tmp_path: Path,
) -> None:
    root = tmp_path / "project"
    _write_stage8_reports(root)

    report = stage19.audit_stage8_release_state(root)

    assert report["stage8_report_present"] is True
    assert report["release_ready"] is False
    assert report["pending_requirements"] == [
        "current_release_audit",
        "evidence_fusion_live_holdout",
        "rollback_validation",
    ]
    assert report["pending_requirement_count"] == 3


def test_model_extension_audit_checks_real_services_and_boundaries(
    tmp_path: Path,
) -> None:
    root = _write_model_project(tmp_path / "project")

    report = stage19.audit_model_extensions(root)

    assert report["ok"] is True
    assert report["status"] == "verified"
    assert report["release_ready"] is False
    assert report["release_binding"]["formal_release_manifest_present"] is False
    assert report["release_binding"]["model_outputs_release_verified"] is False
    assert report["passed_check_count"] == report["check_count"] == 6
    assert all(item["passed"] for item in report["checks"])

    bandgap = report["bandgap_probe"]
    assert bandgap["status"] == "verified"
    assert bandgap["prediction"] == 1.25
    assert bandgap["unit"] == "eV"
    assert len(bandgap["model_sha256"]) == 64
    assert bandgap["uncertainty_status"] == "unavailable"

    structure = report["structure_probe"]
    assert structure["status"] == "verified"
    assert structure["formula"] == "Si"
    assert structure["valid"] is True
    assert structure["engine"] == "pymatgen"
    assert "deterministic" in str(structure["method"])

    mlip = report["mlip_probe"]
    assert mlip["status"] == "requires_live_model"
    assert mlip["prediction"] is None
    assert mlip["review_required"] is True

    active_learning = report["active_learning_probe"]
    assert active_learning["empty_status"] == "requires_live_dataset"
    assert active_learning["empty_training_ingestion_allowed"] is False
    assert active_learning["fixture_status"] == "contract_verified"
    assert active_learning["fixture_only"] is True
    assert active_learning["fixture_training_ingestion_allowed"] is False


def test_release_gate_audit_has_twelve_blocks_and_no_release_binding(
    tmp_path: Path,
) -> None:
    root = _write_model_project(tmp_path / "project")
    _write_stage_reports(root)
    git_state = {
        "branch": "main",
        "head": "a" * 40,
        "working_tree_clean": True,
        "dirty_entry_count": 0,
        "status_available": True,
    }
    stage8 = stage19.audit_stage8_release_state(root)
    model_audit = stage19.audit_model_extensions(root)
    manifests = stage19._discover_release_manifests(root)
    rollback = {
        "actual_rollback_verified": False,
        "isolated_plan_fixture": {"ok": True, "status": "plan_only_fixture_verified"},
        "real_rollback_plan_available": False,
    }
    security_scan = {
        "executed": True,
        "ok": True,
        "status": "passed",
        "failure_count": 0,
        "warning_count": 0,
        "tracked_files_checked": 1,
    }

    report = stage19.audit_release_gates(
        root,
        git_state=git_state,
        stage8=stage8,
        model_audit=model_audit,
        security_scan=security_scan,
        manifests=manifests,
        rollback=rollback,
    )

    assert report["ok"] is True
    assert report["gate_count"] == 12
    assert report["release_ready"] is False
    assert report["release_ready_gate_count"] == 0
    assert report["release_blocking_gate_count"] == 12
    assert all(item.get("status") for item in report["gates"])
    assert all(isinstance(item.get("evidence"), dict) for item in report["gates"])
    security_gate = next(
        item for item in report["gates"] if item["id"] == "security_scan"
    )
    assert security_gate["release_blocking"] is True
    assert security_gate["release_bound"] is False
    assert manifests["formal_manifest_count"] == 0


def test_rollback_fixture_is_plan_only_and_preserves_project_git_head(
    tmp_path: Path,
) -> None:
    root = _write_model_project(tmp_path / "project")
    _write_stage8_reports(root)
    _init_git_repo(root)
    head_before = _git(root, "rev-parse", "HEAD")

    report = stage19.audit_rollback_readiness(
        root,
        manifests=stage19._discover_release_manifests(root),
        stage8=stage19.audit_stage8_release_state(root),
    )

    fixture = report["isolated_plan_fixture"]
    assert report["ok"] is True
    assert report["status"] == "audit_complete_actual_rollback_not_verified"
    assert report["actual_rollback_verified"] is False
    assert report["production_state_modified"] is False
    assert report["project_git_head_unchanged"] is True
    assert fixture["ok"] is True
    assert fixture["scope"] == "isolated_temporary_git_fixture"
    assert fixture["fixture_only"] is True
    assert fixture["production_state_modified"] is False
    assert fixture["fixture_removed_after_check"] is True
    assert _git(root, "rev-parse", "HEAD") == head_before


def test_run_stage19_acceptance_writes_sanitized_release_blocked_reports(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    root = _write_model_project(tmp_path / "project")
    _write_stage_reports(root)
    _init_git_repo(root)
    head_before = _git(root, "rev-parse", "HEAD")

    monkeypatch.setattr(
        stage19,
        "_run_security_scan",
        lambda _root: {
            "executed": True,
            "ok": True,
            "status": "passed",
            "exit_code": 0,
            "failure_count": 0,
            "warning_count": 0,
            "tracked_files_checked": 1,
            "failure_kinds": [],
            "warning_kinds": [],
            "values_printed": False,
        },
    )

    report = stage19.run_stage19_acceptance(root, overwrite=True)

    assert report["ok"] is True
    assert report["status"] == "audit_complete_release_blocked"
    assert report["release_ready"] is False
    assert report["formal_release_manifest_created"] is False
    assert report["actual_rollback_verified"] is False
    assert report["failed_checks"] == []
    assert report["summary"]["release_gate_count"] == 12
    assert report["summary"]["release_ready_gate_count"] == 0
    assert report["summary"]["release_blocking_gate_count"] == 12
    assert report["summary"]["formal_release_manifest_count"] == 0
    assert report["stage8"]["release_ready"] is False
    assert report["stage8"]["pending_requirements"] == [
        "current_release_audit",
        "evidence_fusion_live_holdout",
        "rollback_validation",
    ]
    assert report["acceptance_levels"]["audit_complete"] is True
    assert report["acceptance_levels"]["rollback_plan_fixture_verified"] is True
    assert report["flags"]["release_ready"] is False
    assert report["flags"]["actual_rollback_verified"] is False
    assert report["flags"]["formal_release_manifest_created"] is False
    assert report["flags"]["project_git_head_unchanged"] is True
    assert not (root / "releases").exists()
    assert _git(root, "rev-parse", "HEAD") == head_before

    output_dir = root / "data" / "reports" / "stage19"
    expected_names = {
        "stage19_acceptance.json",
        "stage19_acceptance.md",
        "stage19_release_gate_audit.json",
        "stage19_rollback_readiness.json",
        "stage19_model_extension_audit.json",
    }
    assert {path.name for path in output_dir.iterdir()} == expected_names
    for path in output_dir.iterdir():
        text = path.read_text(encoding="utf-8")
        assert str(root) not in text
        assert "/root/" not in text
        assert "/tmp/" not in text
    markdown = (output_dir / "stage19_acceptance.md").read_text(encoding="utf-8")
    assert "{'stage8_status'" not in markdown
    assert "当前稳定版本：`无`" in markdown

    gates = json.loads(
        (output_dir / "stage19_release_gate_audit.json").read_text(
            encoding="utf-8"
        )
    )
    assert gates["gate_count"] == 12
    assert gates["release_ready"] is False
    assert gates["release_ready_gate_count"] == 0
    assert gates["release_blocking_gate_count"] == 12
