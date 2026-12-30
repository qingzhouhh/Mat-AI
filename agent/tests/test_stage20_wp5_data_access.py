from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from matcurvs_patch.data_governance.contracts import stable_sha256
from matcurvs_patch.runtime.stage20_wp5_data_access import (
    AUDIT_MARKDOWN_NAME,
    ACCESS_MODE_ENV,
    DEFAULT_FINAL_OUTPUT_DIR_REL,
    DEFAULT_OUTPUT_DIR_REL,
    MATRIX_NAME,
    REGISTRY_REL,
    SOURCE_ORDER,
    Stage20WP5DataAccessError,
    WP5_1_NAME,
    WP5_2_NAME,
    WP5_3_NAME,
    audit_wp5_production_gates,
    audit_wp5_source_rights,
    build_wp5_access_matrix,
    run_stage20_wp5_data_access_audit,
)


ROOT = Path(__file__).resolve().parents[2]

FIXTURE_FILES = (
    Path("configs/data_governance/external_source_reviews.v1.json"),
    Path("configs/data_governance/external_sources.v1.json"),
    REGISTRY_REL,
    Path("deploy/mcp_registry.json"),
    Path("mcp_servers/materials_data_tools.py"),
    Path("scripts/local_stack.sh"),
    Path("data/reports/stage9_3/stage9_3_acceptance.json"),
    Path("data/reports/stage14/stage14_acceptance.json"),
    Path("data/reports/stage19/stage19_release_gate_audit.json"),
)


@pytest.fixture(autouse=True)
def _clear_access_mode_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(ACCESS_MODE_ENV, raising=False)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _fixture_project(tmp_path: Path) -> Path:
    project = tmp_path / "project"
    for relative in FIXTURE_FILES:
        source = ROOT / relative
        target = project / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    return project


def _update_registry(project: Path, *, dataset_id: str, changes: dict[str, object]) -> None:
    path = project / REGISTRY_REL
    registry = json.loads(path.read_text(encoding="utf-8"))
    for record in registry["records"]:
        if record.get("dataset_id") == dataset_id:
            record.update(changes)
            break
    else:
        raise AssertionError(f"fixture dataset missing: {dataset_id}")
    core = {key: value for key, value in registry.items() if key != "registry_digest"}
    registry["registry_digest"] = stable_sha256(core)
    _write_json(path, registry)


def _approval(evidence_id: str) -> dict[str, object]:
    return {
        "approved": True,
        "approver": "fixture-data-governance-owner",
        "approved_at": "2026-12-28T00:00:00+00:00",
        "scope": "internal_production_fixture_scope",
        "evidence_id": evidence_id,
    }


def test_wp5_audit_writes_artifacts_and_preserves_read_only_inputs(
    tmp_path: Path,
) -> None:
    project = _fixture_project(tmp_path)
    input_hashes = {relative.as_posix(): _sha256(project / relative) for relative in FIXTURE_FILES}

    report = run_stage20_wp5_data_access_audit(project, overwrite=True)

    assert report["ok"] is True
    assert report["status"] == "wp5_audit_complete_production_access_blocked"
    assert report["wp5_audit_complete"] is True
    assert report["release_ready"] is False
    assert report["production_state_modified"] is False
    assert report["downloads_performed"] is False
    assert report["training_started"] is False

    state = report["production_access_state"]
    assert state["local_audit_allowed_sources"] == list(SOURCE_ORDER)
    assert state["production_approved_sources"] == []
    assert state["external_exposure_approved_sources"] == []
    assert state["external_exposure_enabled"] is False

    expected_paths = {
        DEFAULT_OUTPUT_DIR_REL / WP5_1_NAME,
        DEFAULT_OUTPUT_DIR_REL / WP5_2_NAME,
        DEFAULT_OUTPUT_DIR_REL / WP5_3_NAME,
        DEFAULT_FINAL_OUTPUT_DIR_REL / MATRIX_NAME,
        DEFAULT_FINAL_OUTPUT_DIR_REL / AUDIT_MARKDOWN_NAME,
    }
    assert all((project / relative).is_file() for relative in expected_paths)

    acceptance = json.loads(
        (project / DEFAULT_OUTPUT_DIR_REL / WP5_3_NAME).read_text(encoding="utf-8")
    )
    assert acceptance["release_ready"] is False
    for name, artifact in acceptance["artifacts"].items():
        path = project / artifact["path"]
        assert path.is_file(), name
        if "sha256" in artifact:
            assert _sha256(path) == artifact["sha256"]
    assert "sha256" not in acceptance["artifacts"]["wp5_3_acceptance"]

    matrix = json.loads(
        (project / DEFAULT_FINAL_OUTPUT_DIR_REL / MATRIX_NAME).read_text(encoding="utf-8")
    )
    starry = next(item for item in matrix["sources"] if item["dataset_id"] == "starrydata2")
    assert "component:raw_paper_images:pending_review" in starry[
        "prohibited_or_unresolved_scope"
    ]
    assert "component:standalone_manual_annotations:pending_review" in starry[
        "prohibited_or_unresolved_scope"
    ]

    assert input_hashes == {
        relative.as_posix(): _sha256(project / relative) for relative in FIXTURE_FILES
    }


def test_wp5_refuses_to_overwrite_existing_artifacts(tmp_path: Path) -> None:
    project = _fixture_project(tmp_path)
    run_stage20_wp5_data_access_audit(project, overwrite=True)
    target = project / DEFAULT_OUTPUT_DIR_REL / WP5_3_NAME
    before = target.read_bytes()

    with pytest.raises(Stage20WP5DataAccessError, match="output_already_exists"):
        run_stage20_wp5_data_access_audit(project, overwrite=False)

    assert target.read_bytes() == before


def test_wp5_flag_without_approval_never_upgrades_production_access(
    tmp_path: Path,
) -> None:
    project = _fixture_project(tmp_path)
    _update_registry(
        project,
        dataset_id="jarvis",
        changes={
            "service_exposure_allowed": True,
            "service_exposure_approval": None,
        },
    )

    rights = audit_wp5_source_rights(project)
    gates = audit_wp5_production_gates(project)
    matrix = build_wp5_access_matrix(project, rights, gates)

    assert rights["ok"] is True
    assert gates["policy_allowed_production_sources"] == ["jarvis"]
    assert gates["approved_production_sources"] == []
    assert gates["ok"] is False
    assert "production_policy_does_not_outrun_approval_evidence" in gates[
        "failed_checks"
    ]
    assert "jarvis:service_exposure_approval_evidence_missing" in gates["blockers"]

    jarvis = next(item for item in matrix["sources"] if item["dataset_id"] == "jarvis")
    production = jarvis["access_levels"]["internal_production"]
    assert production["allowed"] is False
    assert production["status"] == "blocked_approval_evidence_missing"
    assert production["reason"] == "service_exposure_approval_evidence_missing"
    assert matrix["production_access_state"]["production_approved_sources"] == []
    assert matrix["release_ready"] is False


def test_wp5_complete_approval_allows_internal_production_only(
    tmp_path: Path,
) -> None:
    project = _fixture_project(tmp_path)
    _update_registry(
        project,
        dataset_id="jarvis",
        changes={
            "service_exposure_allowed": True,
            "service_exposure_approval": _approval("approval-jarvis-production"),
        },
    )

    rights = audit_wp5_source_rights(project)
    gates = audit_wp5_production_gates(project)
    matrix = build_wp5_access_matrix(project, rights, gates)

    assert gates["approved_production_sources"] == ["jarvis"]
    jarvis = next(item for item in matrix["sources"] if item["dataset_id"] == "jarvis")
    production = jarvis["access_levels"]["internal_production"]
    assert production["allowed"] is True
    assert production["status"] == "approved"
    assert production["approval_evidence_recorded"] is True
    assert jarvis["highest_approved_level"] == "internal_production"
    assert matrix["production_access_state"]["production_approved_sources"] == [
        "jarvis"
    ]
    assert matrix["production_access_state"]["external_exposure_approved_sources"] == []
    assert matrix["release_ready"] is False


def test_wp5_external_exposure_requires_prior_production_approval(
    tmp_path: Path,
) -> None:
    project = _fixture_project(tmp_path)
    _update_registry(
        project,
        dataset_id="jarvis",
        changes={
            "external_exposure_allowed": True,
            "external_exposure_approval": _approval("approval-jarvis-external"),
        },
    )

    rights = audit_wp5_source_rights(project)
    gates = audit_wp5_production_gates(project)
    matrix = build_wp5_access_matrix(project, rights, gates)

    jarvis = next(item for item in matrix["sources"] if item["dataset_id"] == "jarvis")
    external = jarvis["access_levels"]["external_exposure"]
    assert external["allowed"] is False
    assert external["reason"] == "internal_production_not_approved"
    assert matrix["production_access_state"]["external_exposure_approved_sources"] == []


def test_wp5_detects_local_audit_environment_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = _fixture_project(tmp_path)
    monkeypatch.setenv(ACCESS_MODE_ENV, "local_audit")

    gates = audit_wp5_production_gates(project)

    runtime = gates["runtime_access_mode"]
    assert runtime["environment_override_detected"] is True
    assert runtime["effective_default_access_mode"] == "local_audit"
    assert runtime["safe_production_default"] is False
    assert "runtime_has_no_local_audit_override" in gates["failed_checks"]


def test_wp5_verifies_mcp_surface_hides_access_mode(tmp_path: Path) -> None:
    project = _fixture_project(tmp_path)

    gates = audit_wp5_production_gates(project)

    surface = gates["mcp_surface"]
    assert surface["all_tools_registered"] is True
    assert surface["public_tools_hide_access_mode"] is True
    assert surface["access_mode_defaults_to_production"] is True
    for name in (
        "query_materials_data",
        "query_jarvis_material",
        "query_starrydata2_curves",
    ):
        tool = surface["tools"][name]
        assert tool["registered"] is True
        assert tool["access_mode_parameter_exposed"] is False
        assert "access_mode" not in tool["parameters"]


def test_wp5_cli_json_and_second_run_guard(tmp_path: Path) -> None:
    project = _fixture_project(tmp_path)
    script = ROOT / "scripts/run_stage20_wp5_audit.py"
    environment = dict(os.environ)
    environment.pop(ACCESS_MODE_ENV, None)
    command = [
        sys.executable,
        str(script),
        "--root",
        str(project),
        "--output-dir",
        "docs/release/stage20/wp5_cli",
        "--final-output-dir",
        "docs/release/stage20",
        "--json",
    ]

    first = subprocess.run(
        command,
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert first.returncode == 0, first.stderr
    payload = json.loads(first.stdout)
    assert payload["status"] == "wp5_audit_complete_production_access_blocked"
    assert (project / "docs/release/stage20/wp5_cli" / WP5_1_NAME).is_file()

    second = subprocess.run(
        command,
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert second.returncode == 2
    failure = json.loads(second.stdout)
    assert failure["ok"] is False
    assert failure["status"] == "failed"
    assert "output_already_exists" in failure["error"]
