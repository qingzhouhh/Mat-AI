from __future__ import annotations

import json
from pathlib import Path
import subprocess

import pytest

from matcurvs_patch.runtime.stage20_git_change_audit import (
    AUDIT_MARKDOWN_NAME,
    CATEGORIES,
    INVENTORY_NAME,
    Stage20GitChangeAuditError,
    run_stage20_wp1_audit,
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


def _write_json(path: Path, payload: dict) -> None:
    _write(path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def _minimal_project(tmp_path: Path) -> tuple[Path, str]:
    root = tmp_path / "project"
    root.mkdir()
    _run_git(root, "init", "-q")
    _run_git(root, "config", "user.name", "WP1 Test")
    _run_git(root, "config", "user.email", "wp1@example.invalid")

    _write(root / ".gitignore", "/data/\n")
    tracked = {
        ".github/workflows/ci.yml": "name: test\n",
        "README.md": "# Test project\n",
        "agent/api.py": '"""API."""\n\nVALUE = 1\n',
        "agent/tests/test_existing.py": "def test_existing():\n    assert True\n",
        "matcurvs_patch/evidence_ranker.py": '"""Ranker."""\n\nVALUE = 1\n',
        "docs/README.md": "# Docs\n",
        "scripts/README.md": "# Scripts\n",
    }
    for relative, content in tracked.items():
        _write(root / relative, content)
    _run_git(root, "add", ".")
    _run_git(root, "commit", "-qm", "fixture")

    _write(root / "agent/api.py", '"""API."""\n\nVALUE = 2\n')
    _write(
        root / "matcurvs_patch/evidence_ranker.py",
        '"""Ranker."""\n\nVALUE = 2\n',
    )
    _write(
        root / "docs/README.md",
        "# Docs\n\nChanged.\n\n"
        "`python example.py --output data/generated/example.json`\n",
    )

    _write(
        root / "mcp_servers/materials_data_tools.py",
        '"""Stage 14 data tools."""\n',
    )
    _write(
        root / "agent/paper_experiment_graph.py",
        '"""Stage 15 paper graph."""\n',
    )
    _write(
        root / "materials_data_service/entity_alignment.py",
        '"""Stage 16 alignment."""\n',
    )
    _write(
        root / "agent/workflows/executor.py",
        '"""Stage 18 workflow executor."""\n',
    )
    _write(
        root / "matcurvs_patch/runtime/release_manifest.py",
        '"""Stage 19 release manifest."""\n',
    )
    _write(
        root / "scripts/data_generation/generate_charts.py",
        '"""Stage 17 synthetic chart generator."""\n',
    )
    _write(root / "check.py", "print('temporary')\n")
    _write(
        root / "matcurvs_patch/model_optimization/candidate.pt",
        b"GGUF" + b"\x00" * 64,
    )

    secret_value = "S3cr3t" + "Value12345"
    credential_line = "API_" + "KEY = " + '"' + secret_value + '"'
    _write(
        root / "configs/model_optimization/credential_fixture.py",
        credential_line + "\n",
    )

    local_path = "/" + "root/" + "private/example.pdf"
    internal_label = "internal" + "-fixture"
    _write(
        root / "agent/workflows/acceptance.py",
        f'"""Acceptance fixture."""\nPATH = "{local_path}"\nLABEL = "{internal_label}"\n',
    )

    _write_json(
        root / "data/reports/stage14/stage14_acceptance.json",
        {
            "schema_version": "test",
            "status": "verified",
            "ok": True,
            "release_ready": False,
            "references": [
                "agent/tests/test_missing_stage14.py",
                "scripts/missing_stage14.py",
            ],
        },
    )
    return root, secret_value


def _status_paths(root: Path) -> list[str]:
    raw = _run_git(root, "status", "--porcelain=v1", "--untracked-files=all")
    return [line[3:] for line in raw.splitlines() if len(line) >= 4]


def test_wp1_inventories_every_change_and_flags_release_risks(
    tmp_path: Path,
) -> None:
    root, secret_value = _minimal_project(tmp_path)
    before_paths = _status_paths(root)
    before_head = _run_git(root, "rev-parse", "HEAD")
    before_cached = _run_git(root, "diff", "--cached", "--name-only")

    summary = run_stage20_wp1_audit(root)

    assert summary["ok"] is True
    assert summary["status"] == "wp1_audit_complete"
    assert summary["wp1_completed"] is True
    assert summary["release_ready"] is False
    assert summary["git"]["head"] == before_head
    assert _run_git(root, "diff", "--cached", "--name-only") == before_cached

    output = root / "docs/release/stage20"
    assert (output / AUDIT_MARKDOWN_NAME).is_file()
    assert (output / INVENTORY_NAME).is_file()
    inventory = json.loads((output / INVENTORY_NAME).read_text(encoding="utf-8"))
    markdown = (output / AUDIT_MARKDOWN_NAME).read_text(encoding="utf-8")

    assert inventory["status"] == "wp1_audit_complete"
    assert inventory["release_ready"] is False
    assert inventory["git"]["status_entry_count"] == len(before_paths)
    assert len(inventory["files"]) == len(before_paths) + 2
    inventory_paths = {item["path"] for item in inventory["files"]}
    assert set(before_paths).issubset(inventory_paths)
    assert inventory_paths >= {
        "docs/release/stage20/" + AUDIT_MARKDOWN_NAME,
        "docs/release/stage20/" + INVENTORY_NAME,
    }

    counts = inventory["summary"]["stage_category_counts"]
    assert set(counts) == set(CATEGORIES)
    assert all(counts[category] > 0 for category in CATEGORIES)
    assert inventory["summary"]["manual_review_required_count"] > 0

    records = {item["path"]: item for item in inventory["files"]}
    assert records["agent/api.py"]["stage_category"] == "Stage 18"
    assert records["agent/api.py"]["affects_existing_functionality"] is True
    assert records["mcp_servers/materials_data_tools.py"]["stage_category"] == "Stage 14"
    assert records["agent/paper_experiment_graph.py"]["stage_category"] == "Stage 15"
    assert records["materials_data_service/entity_alignment.py"]["stage_category"] == "Stage 16"
    assert records["matcurvs_patch/evidence_ranker.py"]["stage_category"] == "Stage 17"
    assert records["scripts/data_generation/generate_charts.py"]["stage_category"] == "Stage 17"
    assert records["agent/workflows/executor.py"]["stage_category"] == "Stage 18"
    assert records["matcurvs_patch/runtime/release_manifest.py"]["stage_category"] == "Stage 19"
    assert records["check.py"]["stage_category"] == "Other"
    assert records["check.py"]["release_candidate_recommendation"] == "hold_out_until_review"

    model_record = records["matcurvs_patch/model_optimization/candidate.pt"]
    assert model_record["asset_profile"]["is_binary"] is True
    assert model_record["asset_profile"]["is_model_asset"] is True
    assert model_record["release_candidate_recommendation"] == "exclude_binary_from_git"
    assert summary["special_checks"]["binary_asset_scan"]["count"] == 1

    credential_record = records[
        "configs/model_optimization/credential_fixture.py"
    ]
    assert credential_record["sensitive_scan"]["contains_sensitive_config"] is True
    assert credential_record["release_candidate_recommendation"] == (
        "block_until_credential_review"
    )
    assert summary["special_checks"]["credential_scan"]["finding_count"] == 1
    serialized = json.dumps(inventory, ensure_ascii=False)
    assert secret_value not in serialized
    assert secret_value not in markdown

    privacy_record = records["agent/workflows/acceptance.py"]
    assert privacy_record["sensitive_scan"]["contains_local_path_reference"] is True
    assert privacy_record["requires_manual_review"] is True
    assert {
        item["kind"] for item in privacy_record["sensitive_scan"]["privacy_findings"]
    } == {"local_absolute_path", "internal_fixture_label"}
    assert "/root/" not in serialized
    assert "/root/" not in markdown
    assert ("internal" + "-fixture") not in markdown

    missing_refs = inventory["reference_audit"]["missing_report_references"]
    assert {
        (item["source_report"], item["reference"])
        for item in missing_refs
    } == {
        (
            "data/reports/stage14/stage14_acceptance.json",
            "agent/tests/test_missing_stage14.py",
        ),
        (
            "data/reports/stage14/stage14_acceptance.json",
            "scripts/missing_stage14.py",
        ),
    }
    stage14 = next(
        row for row in inventory["stage_evidence_matrix"] if row["stage"] == "Stage 14"
    )
    assert stage14["expected"]["report"]["exists"] is True
    assert stage14["expected"]["report"]["git_state"] == "ignored"
    assert inventory["ignored_local_assets"]["stage_reports"]["tracked_count"] == 0
    assert inventory["ignored_local_assets"]["tracked_model_asset_count"] == 0
    assert inventory["ignored_local_assets"]["tracked_raw_data_path_count"] == 0
    assert inventory["documentation_audit"]["gap_count"] > 0
    assert inventory["reference_audit"]["missing_documentation_references"] == []

    output_records = [
        item for item in inventory["files"]
        if item["self_referential_digest_omitted"]
    ]
    assert len(output_records) == 2
    assert all(item["sha256"] is None for item in output_records)
    assert (
        root / "agent/tests/test_existing.py"
    ).read_text(encoding="utf-8") == "def test_existing():\n    assert True\n"


def test_wp1_requires_explicit_overwrite_without_touching_existing_content(
    tmp_path: Path,
) -> None:
    root, _ = _minimal_project(tmp_path)
    tracked_before = (root / "agent/api.py").read_bytes()
    untracked_before = (root / "check.py").read_bytes()
    head_before = _run_git(root, "rev-parse", "HEAD")

    run_stage20_wp1_audit(root)
    first_inventory = json.loads(
        (root / "docs/release/stage20" / INVENTORY_NAME).read_text(encoding="utf-8")
    )
    first_doc_reference_count = first_inventory["reference_audit"][
        "documentation_reference_count"
    ]

    with pytest.raises(Stage20GitChangeAuditError, match="stage20_wp1_output_exists"):
        run_stage20_wp1_audit(root)

    rerun = run_stage20_wp1_audit(root, overwrite=True)
    assert rerun["ok"] is True
    assert rerun["release_ready"] is False
    second_inventory = json.loads(
        (root / "docs/release/stage20" / INVENTORY_NAME).read_text(encoding="utf-8")
    )
    assert second_inventory["reference_audit"][
        "documentation_reference_count"
    ] == first_doc_reference_count
    assert _run_git(root, "rev-parse", "HEAD") == head_before
    assert _run_git(root, "diff", "--cached", "--name-only") == ""
    assert (root / "agent/api.py").read_bytes() == tracked_before
    assert (root / "check.py").read_bytes() == untracked_before


def test_wp1_cli_entry_exists_and_targets_stage20_outputs() -> None:
    script = ROOT / "scripts/run_stage20_wp1_audit.py"
    assert script.is_file()
    assert "run_stage20_wp1_audit" in script.read_text(encoding="utf-8")
