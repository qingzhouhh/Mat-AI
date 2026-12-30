from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from matcurvs_patch.runtime import stage20_wp6_6_baseline as wp6_6_0


ROOT = Path(__file__).resolve().parents[2]
STAGE20_SOURCE = ROOT / "docs/release/stage20"
OUTPUT_RELATIVE_PATHS = (
    Path("docs/release/stage20/wp6_model_dependencies/wp6_6_baseline.json"),
    Path("docs/release/stage20/wp6_model_dependencies/wp6_6_blocker_mapping.json"),
    Path("docs/release/stage20/WP6_6_BASELINE_REPORT.md"),
)
HISTORICAL_RELATIVE_PATHS = (
    Path("docs/release/stage20/WP6_6_FINAL_CLOSEOUT.md"),
    Path("docs/release/stage20/wp6_model_dependencies/wp6_6_final_closeout.json"),
    Path("docs/release/stage20/wp6_model_dependencies/wp6_6_acceptance.json"),
    Path("docs/release/stage20/wp6_model_dependencies/wp6_6_artifact_manifest.json"),
)
EXTRA_SOURCE_FILES = (
    Path("deploy/model_assets.manifest.json"),
    Path("THIRD_PARTY_NOTICES.md"),
    Path("data/reports/stage8/live_model_acceptance.json"),
    Path("data/reports/stage8/stage8_acceptance.json"),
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


def _project_snapshot(tmp_path: Path) -> Path:
    project = tmp_path / "project"
    shutil.copytree(STAGE20_SOURCE, project / "docs/release/stage20")
    for relative in EXTRA_SOURCE_FILES:
        source = ROOT / relative
        target = project / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    for relative in OUTPUT_RELATIVE_PATHS:
        target = project / relative
        if target.exists():
            target.unlink()
    return project


def _run(project: Path, *, overwrite: bool = False) -> dict[str, object]:
    return wp6_6_0.run_stage20_wp6_6_baseline(
        project,
        overwrite=overwrite,
    )


def test_wp6_6_0_builds_complete_traceable_baseline(tmp_path: Path) -> None:
    project = _project_snapshot(tmp_path)
    historical_before = {
        relative: _sha256_file(project / relative)
        for relative in HISTORICAL_RELATIVE_PATHS
    }

    report = _run(project)
    assert report["status"] == "wp6_6_0_baseline_complete"
    assert report["ok"] is True
    assert report["wp6_6_0_baseline_complete"] is True
    assert report["release_ready"] is False
    assert report["formal_release_manifest_created"] is False
    assert report["wp6_6_1_started"] is False
    assert report["wp7_started"] is False
    assert report["failed_checks"] == []

    baseline = _load(project / OUTPUT_RELATIVE_PATHS[0])
    mapping = _load(project / OUTPUT_RELATIVE_PATHS[1])
    source_matrix = _load(
        project
        / "docs/release/stage20/wp6_model_dependencies/"
        "wp6_5_release_blocker_matrix.json"
    )

    summary = baseline["baseline_summary"]
    assert summary["blocker_count"] == 18
    assert summary["formal_release_blocking_count"] == 16
    assert summary["core_agent_blocking_count"] == 2
    assert summary["mandatory_blocker_count"] == 7
    assert summary["blocker_ids_unique"] is True
    assert summary["source_unresolved_count"] == 0
    assert summary["unresolved_blocker_count"] == 18

    blockers = baseline["blockers"]
    assert isinstance(blockers, list)
    assert blockers == source_matrix["blockers"]
    assert len({item["blocker_id"] for item in blockers}) == 18

    mappings = mapping["mappings"]
    assert isinstance(mappings, list)
    assert len(mappings) == 18
    raw_by_id = {
        item["blocker_id"]: item
        for item in source_matrix["blockers"]
        if isinstance(item, dict)
    }
    required_mapping_fields = {
        "blocker_id",
        "blocker_category",
        "original_status",
        "current_status",
        "normalized_status",
        "affected_profile",
        "affected_asset",
        "root_cause",
        "root_cause_status",
        "resolution_method",
        "required_authorization",
        "external_dependency",
        "acceptance_criteria",
        "evidence_required",
        "next_action",
        "estimated_risk",
        "cannot_resolve_reason",
        "owner_work_package",
        "related_work_packages",
        "source_refs",
        "source_blocker",
    }
    for item in mappings:
        assert isinstance(item, dict)
        assert required_mapping_fields <= set(item)
        assert item["source_blocker"] == raw_by_id[item["blocker_id"]]
        assert item["owner_work_package"] != "unmapped"
        assert item["acceptance_criteria"]
        assert item["evidence_required"]
        assert item["normalized_status"] in wp6_6_0.ALLOWED_NORMALIZED_STATUSES
        assert item["normalized_status"] not in {
            "resolved_pending_verification",
            "verified_resolved",
        }
        auth = item["required_authorization"]
        if auth["required"] or auth["conditional"]:
            assert auth["types"]
            assert auth["evidence_required"]
        assert all(ref["exists"] for ref in item["source_ref_verification"])

    mandatory = baseline["mandatory_blockers"]
    assert isinstance(mandatory, list)
    assert len(mandatory) == 7
    assert {item["mandatory_id"] for item in mandatory} == set(
        wp6_6_0.EXPECTED_MANDATORY_IDS
    )
    assert all(item["mandatory_preserved"] for item in mandatory)

    assert baseline["mapping_ref"]["sha256"] == mapping["mapping_digest"]
    assert mapping["mapping_digest"] == wp6_6_0._canonical_json_sha256(
        mapping,
        exclude="mapping_digest",
    )
    assert baseline["baseline_digest"] == wp6_6_0._canonical_json_sha256(
        baseline,
        exclude="baseline_digest",
    )
    assert baseline["source_count_reconciliation"]["consistent"] is True
    assert baseline["source_count_reconciliation"]["differences"] == []
    assert all(
        not value for value in baseline["read_only_boundaries"].values()
    )

    for ref, digest in baseline["source_digests"].items():
        assert isinstance(ref, str)
        if isinstance(digest, dict) and digest.get("exists"):
            path = project / ref.split("#", 1)[0]
            assert path.is_file()
            assert digest["sha256"] == _sha256_file(path)

    markdown = (project / OUTPUT_RELATIVE_PATHS[2]).read_text(encoding="utf-8")
    assert "WP6.6.0" in markdown
    assert "WP6_5-BLK-018" in markdown
    assert "wp6_6_0_baseline_complete" in markdown

    assert historical_before == {
        relative: _sha256_file(project / relative)
        for relative in HISTORICAL_RELATIVE_PATHS
    }


def test_wp6_6_0_requires_explicit_overwrite(tmp_path: Path) -> None:
    project = _project_snapshot(tmp_path)
    _run(project)
    before = {
        relative: _sha256_file(project / relative)
        for relative in OUTPUT_RELATIVE_PATHS
    }
    with pytest.raises(
        wp6_6_0.Stage20WP6_6BaselineError,
        match="report_files_exist",
    ):
        _run(project, overwrite=False)
    assert before == {
        relative: _sha256_file(project / relative)
        for relative in OUTPUT_RELATIVE_PATHS
    }
    report = _run(project, overwrite=True)
    assert report["ok"] is True


def test_wp6_6_0_refuses_to_overwrite_historical_closeout(tmp_path: Path) -> None:
    project = _project_snapshot(tmp_path)
    historical = project / HISTORICAL_RELATIVE_PATHS[0]
    original = _sha256_file(historical)
    with pytest.raises(
        wp6_6_0.Stage20WP6_6BaselineError,
        match="output_path_collides_with_input",
    ):
        wp6_6_0.run_stage20_wp6_6_baseline(
            project,
            markdown_path=HISTORICAL_RELATIVE_PATHS[0],
            overwrite=True,
        )
    assert _sha256_file(historical) == original


def test_wp6_6_0_reports_count_discrepancy_without_rewriting_source(
    tmp_path: Path,
) -> None:
    project = _project_snapshot(tmp_path)
    acceptance_path = (
        project
        / "docs/release/stage20/wp6_model_dependencies/wp6_5_acceptance.json"
    )
    acceptance = _load(acceptance_path)
    summary = acceptance["summary"]
    assert isinstance(summary, dict)
    summary["blocker_count"] = 17
    _write(acceptance_path, acceptance)

    report = _run(project)
    assert report["ok"] is False
    assert report["status"] == "wp6_6_0_baseline_incomplete"
    assert "source_blocker_count_consistent" in report["failed_checks"]

    baseline = _load(project / OUTPUT_RELATIVE_PATHS[0])
    assert baseline["baseline_summary"]["blocker_count"] == 18
    reconciliation = baseline["source_count_reconciliation"]
    assert reconciliation["consistent"] is False
    assert any(
        item["path"].endswith("wp6_5_acceptance.json")
        and item["observed"] == 17
        for item in reconciliation["differences"]
    )
    assert _load(acceptance_path)["summary"]["blocker_count"] == 17


def test_wp6_6_0_does_not_fabricate_missing_source_blocker(tmp_path: Path) -> None:
    project = _project_snapshot(tmp_path)
    matrix_path = (
        project
        / "docs/release/stage20/wp6_model_dependencies/"
        "wp6_5_release_blocker_matrix.json"
    )
    matrix = _load(matrix_path)
    blockers = matrix["blockers"]
    assert isinstance(blockers, list)
    removed = blockers.pop(0)
    assert isinstance(removed, dict)
    _write(matrix_path, matrix)

    report = _run(project)
    assert report["ok"] is False
    assert report["status"] == "wp6_6_0_baseline_incomplete"
    assert "blocker_count_is_18" in report["failed_checks"]
    assert "mapping_specs_exact_cover" in report["failed_checks"]

    baseline = _load(project / OUTPUT_RELATIVE_PATHS[0])
    assert baseline["baseline_summary"]["blocker_count"] == 17
    assert baseline["validation_results"]["missing_mapping_ids_in_source"] == [
        removed["blocker_id"]
    ]
    assert len(baseline["blockers"]) == 17


def test_wp6_6_0_cli_supports_json_contract(tmp_path: Path) -> None:
    project = _project_snapshot(tmp_path)
    script = ROOT / "scripts/run_stage20_wp6_6_baseline.py"
    help_run = subprocess.run(
        [sys.executable, str(script), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_run.returncode == 0
    assert "--overwrite" in help_run.stdout
    assert "--json" in help_run.stdout

    completed = subprocess.run(
        [sys.executable, str(script), "--root", str(project), "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout)
    assert payload["ok"] is True
    assert payload["status"] == "wp6_6_0_baseline_complete"
    assert payload["release_ready"] is False
