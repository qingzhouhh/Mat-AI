from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from matcurvs_patch.runtime import stage20_wp6_final_closeout as wp6_6


ROOT = Path(__file__).resolve().parents[2]
STAGE20_SOURCE = ROOT / "docs/release/stage20"
OUTPUT_RELATIVE_PATHS = (
    Path("docs/release/stage20/wp6_model_dependencies/wp6_6_final_closeout.json"),
    Path("docs/release/stage20/wp6_model_dependencies/wp6_6_acceptance.json"),
    Path("docs/release/stage20/wp6_model_dependencies/wp6_6_artifact_manifest.json"),
    Path("docs/release/stage20/WP6_6_FINAL_CLOSEOUT.md"),
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load(path: Path) -> dict[str, object]:
    value = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(value, dict)
    return value


def _write(path: Path, payload: dict[str, object]) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _project_snapshot(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    project = tmp_path / "project"
    shutil.copytree(STAGE20_SOURCE, project / "docs/release/stage20")
    for relative in (
        Path("docs/README.md"),
        Path("scripts/README.md"),
    ):
        source = ROOT / relative
        target = project / relative
        if source.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    for relative in OUTPUT_RELATIVE_PATHS:
        target = project / relative
        if target.exists():
            target.unlink()

    monitored = {
        "docs/release/stage20/wp6_model_dependencies/wp6_final_acceptance.json",
        "docs/release/stage20/WP6_FINAL_AUDIT.md",
        "docs/release/stage20/wp6_model_dependencies/wp6_5_acceptance.json",
        "docs/release/stage20/wp6_model_dependencies/wp6_5_release_blocker_matrix.json",
    }
    hashes = {
        relative: _sha256_file(project / relative)
        for relative in monitored
        if (project / relative).is_file()
    }
    return project, hashes


def _run(project: Path, *, overwrite: bool = True) -> dict[str, object]:
    return wp6_6.run_stage20_wp6_final_closeout(project, overwrite=overwrite)


def test_wp6_6_reconciles_full_wp6_evidence_without_release_approval(
    tmp_path: Path,
) -> None:
    project, monitored_before = _project_snapshot(tmp_path)
    report = _run(project)

    assert report["ok"] is True
    assert report["status"] == "wp6_6_closeout_complete_release_blocked"
    assert report["wp6_6_closeout_complete"] is True
    assert report["release_ready"] is False
    assert report["release_manifest"] is False
    assert report["formal_release_manifest_created"] is False
    assert report["wp7_started"] is False
    assert report["failed_checks"] == []

    summary = report["summary"]
    assert summary["asset_count"] == 108
    assert summary["verified_fingerprint_count"] == 104
    assert summary["model_asset_count"] == 18
    assert summary["existing_model_asset_count"] == 14
    assert summary["missing_model_asset_count"] == 4
    assert summary["license_subject_count"] == 29
    assert summary["license_approved_count"] == 0
    assert summary["profile_admitted_count"] == 0
    assert summary["profile_blocked_count"] == 3
    assert summary["profile_excluded_count"] == 2
    assert summary["blocker_count"] == 18
    assert summary["mandatory_blocker_count"] == 7
    assert summary["wp6_4_complete"] is False
    assert summary["clean_rebuild_verified"] is False
    assert summary["gpu_integrity_reverified"] is False
    assert summary["failed_check_count"] == 0

    assert {item["mandatory_id"] for item in report["consistency"]["mandatory_preservation"]} == {
        "sse_starlette_version_mismatch",
        "clean_rebuild_not_verified",
        "gpu_integrity_not_verified",
        "independent_human_holdout_missing",
        "formal_release_manifest_missing",
        "verified_rollback_missing",
        "data_production_authorization_incomplete",
    }
    assert report["artifact_verification"]["summary"]["failed_count"] == 0
    assert all(item["ok"] for item in report["component_digests"])
    assert report["checks"]["release_flags_fail_closed"] is True
    assert report["checks"]["read_only_boundaries_preserved"] is True

    acceptance_path = project / OUTPUT_RELATIVE_PATHS[1]
    acceptance = _load(acceptance_path)
    assert acceptance["release_ready"] is False
    assert acceptance["release_manifest"] is False
    assert acceptance["artifact_sha256"]["final_closeout"]["sha256"] == _sha256_file(
        project / OUTPUT_RELATIVE_PATHS[0]
    )

    manifest = _load(project / OUTPUT_RELATIVE_PATHS[2])
    assert manifest["release_manifest"] is False
    for reference in manifest["artifacts"].values():
        assert reference["exists"] is True
        assert reference["sha256"] == _sha256_file(project / reference["path"])

    assert monitored_before == {
        relative: _sha256_file(project / relative)
        for relative in monitored_before
    }


def test_wp6_6_requires_explicit_overwrite(tmp_path: Path) -> None:
    project, _ = _project_snapshot(tmp_path)
    _run(project, overwrite=True)
    with pytest.raises(wp6_6.Stage20WP6FinalCloseoutError, match="report_files_exist"):
        _run(project, overwrite=False)
    report = _run(project, overwrite=True)
    assert report["release_ready"] is False


def test_wp6_6_detects_cross_report_tampering(tmp_path: Path) -> None:
    project, _ = _project_snapshot(tmp_path)
    acceptance_path = (
        project
        / "docs/release/stage20/wp6_model_dependencies/wp6_5_acceptance.json"
    )
    acceptance = _load(acceptance_path)
    summary = acceptance["summary"]
    assert isinstance(summary, dict)
    summary["model_asset_count"] = 17
    acceptance["release_ready"] = True
    _write(acceptance_path, acceptance)

    report = _run(project)
    assert report["ok"] is False
    assert report["status"] == "wp6_6_closeout_incomplete"
    assert report["wp6_6_closeout_complete"] is False
    assert report["release_ready"] is False
    assert "artifact_references_valid" in report["failed_checks"]
    assert "wp6_5_summary_consistent" in report["failed_checks"]
    assert "release_flags_fail_closed" in report["failed_checks"]


def test_wp6_6_detects_missing_mandatory_blocker_preservation(
    tmp_path: Path,
) -> None:
    project, _ = _project_snapshot(tmp_path)
    blocker_path = (
        project
        / "docs/release/stage20/wp6_model_dependencies/"
        "wp6_5_release_blocker_matrix.json"
    )
    blocker_matrix = _load(blocker_path)
    blockers = blocker_matrix["blockers"]
    assert isinstance(blockers, list)
    for item in blockers:
        if isinstance(item, dict) and item.get("mandatory_id") == "sse_starlette_version_mismatch":
            item["mandatory_preserved"] = False
    _write(blocker_path, blocker_matrix)

    report = _run(project)
    assert report["ok"] is False
    assert "mandatory_blockers_preserved" in report["failed_checks"]
    assert report["release_ready"] is False


def test_wp6_6_cli_help_is_available() -> None:
    script = ROOT / "scripts/run_stage20_wp6_final_closeout.py"
    completed = subprocess.run(
        [sys.executable, str(script), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0
    assert "--overwrite" in completed.stdout
    assert "--json" in completed.stdout


def test_wp6_6_refuses_to_overwrite_historical_input(tmp_path: Path) -> None:
    project, _ = _project_snapshot(tmp_path)
    historical = project / "docs/release/stage20/WP6_FINAL_AUDIT.md"
    original = _sha256_file(historical)
    with pytest.raises(
        wp6_6.Stage20WP6FinalCloseoutError,
        match="output_path_collides_with_input",
    ):
        wp6_6.run_stage20_wp6_final_closeout(
            project,
            markdown_path=Path("docs/release/stage20/WP6_FINAL_AUDIT.md"),
            overwrite=True,
        )
    assert _sha256_file(historical) == original
