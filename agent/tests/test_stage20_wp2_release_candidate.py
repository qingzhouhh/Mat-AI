from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess

import pytest

from matcurvs_patch.runtime.stage20_release_candidate import (
    ASSET_SCHEMA_NAME,
    DESIGN_NAME,
    INVENTORY_NAME,
    REQUIRED_ASSET_FIELDS,
    Stage20ReleaseCandidateError,
    run_stage20_wp2_audit,
    validate_release_candidate_inventory,
)


ROOT = Path(__file__).resolve().parents[2]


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


def _minimal_project(tmp_path: Path) -> tuple[Path, bytes]:
    root = tmp_path / "project"
    root.mkdir()
    _run_git(root, "init", "-q")
    _run_git(root, "config", "user.name", "WP2 Test")
    _run_git(root, "config", "user.email", "wp2@example.invalid")
    _write(root / ".gitignore", "/data/\n/models/\n")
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
                    "source_url": "https://api.materialsproject.org/",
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
                            "bytes": 10,
                        }
                    ],
                }
            ],
        },
    )
    raw_payload = b'{"mp":"fixture"}\n'
    _write(root / "data/external/raw/mp/summary.jsonl", raw_payload)
    _write_json(
        root / "data/external/raw/mp/download_manifest.json",
        {
            "file": str(root / "data/external/raw/mp/summary.jsonl"),
            "sha256": _sha256(raw_payload),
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
                    "license": {"spdx": "UNVERIFIED"},
                },
                {
                    "id": "missing-vision",
                    "role": "vision",
                    "source": {"kind": "fixture", "repository": "fixture/vision"},
                    "paths": ["models/missing.pt"],
                    "bytes": 5,
                    "sha256": "b" * 64,
                    "profiles": ["full_demo"],
                    "license": {"spdx": "UNVERIFIED"},
                },
            ],
        },
    )
    gates = [
        {
            "id": gate_id,
            "status": "needs_review",
            "release_bound": False,
        }
        for gate_id in (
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
    ]
    _write_json(
        root / "data/reports/stage19/stage19_release_gate_audit.json",
        {
            "schema_version": "test-release-gates",
            "status": "audit_complete_release_blocked",
            "release_ready": False,
            "gates": gates,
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
        root / "data/reports/stage8/rollback_validation.json",
        {
            "schema_version": "test-rollback",
            "status": "needs_review",
            "ok": False,
            "actual_rollback_verified": False,
        },
    )
    _write(root / "docs/README.md", "# Docs\n")
    _run_git(root, "add", ".")
    _run_git(root, "commit", "-qm", "fixture")
    _write(root / "scripts/new_helper.py", '"""Untracked source change."""\n')
    return root, model_payload


def _asset_by_id(inventory: dict, asset_id: str) -> dict:
    return next(item for item in inventory["assets"] if item["asset_id"] == asset_id)


def test_wp2_binds_candidate_assets_schema_and_evidence(tmp_path: Path) -> None:
    root, model_payload = _minimal_project(tmp_path)
    head_before = _run_git(root, "rev-parse", "HEAD")
    staged_before = _run_git(root, "diff", "--cached", "--name-only")

    summary = run_stage20_wp2_audit(root)

    assert summary["ok"] is True
    assert summary["status"] == "wp2_candidate_binding_complete_release_blocked"
    assert summary["wp2_completed"] is True
    assert summary["release_ready"] is False
    assert summary["formal_release_manifest_created"] is False
    assert _run_git(root, "rev-parse", "HEAD") == head_before
    assert _run_git(root, "diff", "--cached", "--name-only") == staged_before
    assert not (root / "data/release_manifest.json").exists()

    output = root / "docs/release/stage20"
    assert (output / DESIGN_NAME).is_file()
    assert (output / ASSET_SCHEMA_NAME).is_file()
    assert (output / INVENTORY_NAME).is_file()

    schema = json.loads((output / ASSET_SCHEMA_NAME).read_text(encoding="utf-8"))
    assert schema["candidate_only"] is True
    assert schema["formal_release_manifest_allowed"] is False
    assert schema["required_asset_fields"] == list(REQUIRED_ASSET_FIELDS)
    assert schema["missing_asset_contract"] == {
        "verification_status": "missing",
        "release_eligible": False,
    }

    inventory = json.loads((output / INVENTORY_NAME).read_text(encoding="utf-8"))
    assert inventory["candidate_kind"] == "release_candidate"
    assert inventory["official"] is False
    assert inventory["release_manifest"] is False
    assert inventory["release_ready"] is False
    assert inventory["git"]["head"] == head_before
    assert inventory["git"]["working_tree_clean"] is False
    assert len(inventory["gates"]) == 12
    assert all(gate["evidence"] for gate in inventory["gates"])
    assert all(
        gate["candidate_release_eligible"] is False
        for gate in inventory["gates"]
    )

    for asset in inventory["assets"]:
        assert set(REQUIRED_ASSET_FIELDS) <= set(asset)
        assert asset["release_eligible"] is False

    source = _asset_by_id(inventory, "source:workspace")
    assert source["verification_status"] == "verified_worktree_manifest"
    assert source["details"]["source_file_count"] >= 8
    assert source["authorization_status"] == "repository_license"

    model = _asset_by_id(inventory, "model:chat-model")
    assert model["verification_status"] == "verified"
    assert model["sha256"] == _sha256(model_payload)
    assert model["authorization_status"] == "pending_review"
    missing_model = _asset_by_id(inventory, "model:missing-vision")
    assert missing_model["verification_status"] == "missing"
    assert missing_model["release_eligible"] is False
    assert missing_model["required_for_release"] is True

    data = _asset_by_id(inventory, "data:materials_project")
    assert data["verification_status"] == "verified_file_digest"
    assert data["authorization_status"] == "local_audit_only"
    assert data["details"]["review_status"] == "pending_review"

    dataset = _asset_by_id(inventory, "data:matcurvs-l1-stage4-v1")
    assert dataset["authorization_status"] == "local_audit_only"
    assert dataset["verification_status"] == (
        "manifest_verified_content_digest_unverified"
    )

    rollback = _asset_by_id(inventory, "rollback:previous-release")
    assert rollback["verification_status"] == "missing"
    assert inventory["components"]["rollback"]["actual_rollback_verified"] is False

    check = validate_release_candidate_inventory(
        inventory,
        root=root,
        verify_files=True,
    )
    assert check["ok"] is True
    assert check["verified_file_count"] >= 5

    serialized = json.dumps(inventory, ensure_ascii=False)
    design = (output / DESIGN_NAME).read_text(encoding="utf-8")
    assert str(root) not in serialized
    assert str(root) not in design
    assert "release_candidate" in design
    assert "data/release_manifest.json" in design


def test_wp2_requires_explicit_overwrite_and_preserves_workspace(tmp_path: Path) -> None:
    root, _ = _minimal_project(tmp_path)
    model_before = (root / "models/model.pt").read_bytes()
    source_before = (root / "agent/api.py").read_bytes()
    head_before = _run_git(root, "rev-parse", "HEAD")

    run_stage20_wp2_audit(root)
    with pytest.raises(
        Stage20ReleaseCandidateError,
        match="stage20_wp2_output_exists",
    ):
        run_stage20_wp2_audit(root)

    rerun = run_stage20_wp2_audit(root, overwrite=True)
    assert rerun["ok"] is True
    assert rerun["release_ready"] is False
    assert _run_git(root, "rev-parse", "HEAD") == head_before
    assert _run_git(root, "diff", "--cached", "--name-only") == ""
    assert (root / "models/model.pt").read_bytes() == model_before
    assert (root / "agent/api.py").read_bytes() == source_before
    assert not (root / "data/release_manifest.json").exists()


def test_wp2_validator_detects_tampered_digest_and_changed_asset(tmp_path: Path) -> None:
    root, _ = _minimal_project(tmp_path)
    run_stage20_wp2_audit(root)
    path = root / "docs/release/stage20" / INVENTORY_NAME
    inventory = json.loads(path.read_text(encoding="utf-8"))

    tampered = json.loads(json.dumps(inventory))
    tampered["release_ready"] = True
    check = validate_release_candidate_inventory(tampered, root=root)
    assert check["ok"] is False
    assert any("candidate_digest" in error for error in check["errors"])

    _write(root / "models/model.pt", b"changed-weight-content")
    changed = validate_release_candidate_inventory(
        inventory,
        root=root,
        verify_files=True,
    )
    assert changed["ok"] is False
    assert any("sha256 does not match models/model.pt" in item for item in changed["errors"])

    _write(root / "agent/api.py", '"""Changed API."""\n')
    source_changed = validate_release_candidate_inventory(
        inventory,
        root=root,
        verify_files=True,
    )
    assert source_changed["ok"] is False
    assert any(
        "source file sha256 does not match agent/api.py" in item
        for item in source_changed["errors"]
    )


def test_wp2_cli_entry_targets_stage20_outputs() -> None:
    script = ROOT / "scripts/run_stage20_wp2_audit.py"
    assert script.is_file()
    source = script.read_text(encoding="utf-8")
    assert "run_stage20_wp2_audit" in source
    assert "--hash-large-files" in source
