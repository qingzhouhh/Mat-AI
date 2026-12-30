from __future__ import annotations

import json
from pathlib import Path
import re

import pytest

from matcurvs_patch.model_optimization.model_history_audit import (
    REPORT_FILENAMES,
    build_wp10_0_audit,
    render_reports,
    sha256_file,
    write_wp10_0_audit,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def real_audit() -> dict:
    required = (
        PROJECT_ROOT / "data/governance/matcurvs_l1_stage4_v1/dataset_manifest.json",
        PROJECT_ROOT / "data/synthetic/governance_charts_12k/dataset_manifest.json",
        PROJECT_ROOT / "data/model_optimization_pilot/foreground_baseline_holdout_v1.json",
        PROJECT_ROOT / "deploy/model_assets.manifest.json",
    )
    if not all(path.is_file() for path in required):
        pytest.skip("WP10.0 local evidence is not available in this checkout")
    return build_wp10_0_audit(PROJECT_ROOT)


def test_real_audit_is_read_only_and_evidence_complete(real_audit: dict) -> None:
    scope = real_audit["scope"]
    assert scope["read_only_audit"] is True
    assert scope["training_executed"] is False
    assert scope["inference_executed"] is False
    assert scope["model_weights_modified"] is False
    assert scope["dataset_modified"] is False
    assert scope["holdout_modified"] is False
    assert scope["service_started_or_stopped"] is False
    assert scope["git_write_operations_performed"] is False
    assert scope["formal_release_manifest_created"] is False

    acceptance = real_audit["acceptance"]
    assert acceptance["wp10_0_audit_complete"] is True
    assert acceptance["wp10_1_started"] is False
    assert acceptance["model_training_started"] is False
    assert acceptance["model_promotion_allowed"] is False
    assert acceptance["scientific_validation_complete"] is False
    assert acceptance["g7_ready"] is False
    assert acceptance["g8_approved"] is False
    assert acceptance["release_ready"] is False
    assert acceptance["historical_reports_overwritten"] is False
    assert real_audit["validation_results"]["all_evidence_sources_present"] is True


def test_historical_models_and_promotion_decisions_are_preserved(real_audit: dict) -> None:
    history = real_audit["model_history"]
    assert history["legacy_training_runs"]["counts"] == {
        "run_directories": 71,
        "with_run_manifest": 12,
        "with_metrics_csv": 58,
        "with_progress_json": 27,
        "with_split_json": 28,
        "with_weight_or_model_file": 59,
    }
    assert history["candidate_training_runs"]["candidate_run_count"] == 7
    promotions = history["promotion_decisions"]
    assert promotions["decision_count"] == 6
    assert promotions["all_retain_baseline"] is True
    assert promotions["production_promoted_count"] == 0
    assert all(
        item["decision"] == "retain_baseline"
        and item["production_promoted"] is False
        for item in promotions["decisions"]
    )
    assert history["stage10_task_coverage"]["verified_task_count"] == 4
    statuses = {
        name: item["status"]
        for name, item in history["stage10_task_coverage"]["tasks"].items()
    }
    assert statuses["embedding_centerline"] == "needs_review"
    assert {
        name for name, status in statuses.items()
        if status == "requires_live_dataset"
    } == {"evidence_fusion", "legend_binding", "ocr"}


def test_training_config_findings_expose_real_drift(real_audit: dict) -> None:
    findings = real_audit["training_config"]["findings"]
    by_id = {item["finding_id"]: item for item in findings}

    for stem in (
        "embedding_candidate_v2",
        "foreground_candidate_v1",
        "foreground_candidate_v2_official_iou",
        "foreground_candidate_v3_synth2000",
    ):
        assert f"split_language_ambiguity:{stem}" in by_id
    for stem in (
        "foreground_candidate_v1",
        "foreground_candidate_v2_official_iou",
        "foreground_candidate_v3_synth2000",
    ):
        assert f"implicit_foreground_learning_rate:{stem}" in by_id

    mismatch = by_id["declared_real_weight_mismatch"]
    assert [item["declared_real_weight"] for item in mismatch["configs"]] == [4.0, 4.0]
    assert mismatch["candidate_runs"] == [
        "foreground_governed_candidate_v2_official_iou",
        "foreground_governed_candidate_v3_synth2000",
    ]
    assert "3.0 applies" in mismatch["detail"]
    assert "descriptive_config_not_bound_to_foreground_embedding_cli" in by_id
    assert "legacy_runs_missing_config_manifest" in by_id


def test_model_asset_fallbacks_symlinks_and_license_are_explicit(real_audit: dict) -> None:
    assets = real_audit["model_history"]["project_model_assets"]
    assert assets["project_model_asset_count"] == 8
    assert assets["license_unverified_count"] == 8
    assert assets["primary_path_missing_count"] == 2
    assert assets["fallback_resolved_count"] == 2
    by_id = {item["asset_id"]: item for item in assets["project_model_assets"]}

    foreground = by_id["project-foreground-hybrid"]
    assert foreground["primary_path_missing"] is True
    assert foreground["fallback_resolved"] is True
    assert foreground["resolved_path"] == (
        "training_runs/l1_foreground_20261210/"
        "mask2foremer_l1_q12_d3_h256_best.pt"
    )
    assert foreground["sha256_matches"] is True

    router = by_id["project-instance-router"]
    assert router["primary_path_missing"] is True
    assert router["fallback_resolved"] is True
    assert router["resolved_path"] == (
        "training_runs/embedding_mix725_v2_1e/embedding_best.pt"
    )
    assert router["sha256_matches"] is True

    axis = by_id["matcurvs-axis-yolo"]["configured_paths"][0]
    assert axis["path"] == "models/axisLine.pt"
    assert axis["is_symlink"] is True
    assert str(axis["symlink_target"]).startswith("<external>/")

    release_artifacts = real_audit["model_history"]["model_release_artifacts"]
    assert release_artifacts["manifest_count"] == 1
    assert release_artifacts["all_discovered_hashes_match"] is True
    manifest = release_artifacts["manifests"][0]
    assert manifest["path"] == "dist/Mat-AI-model-assets-v1/RELEASE_MANIFEST.json"
    assert manifest["release_id"] == "Mat-AI-model-assets-v1"
    assert manifest["matched_file_count"] == 4
    assert manifest["platform_formal_release"] is False


def test_governed_data_and_candidate_usage_lineage(real_audit: dict) -> None:
    lineage = real_audit["data_lineage"]
    governed = lineage["governed_matcurvs"]
    assert governed["dataset_digest_matches"] is True
    assert governed["all_declared_file_hashes_match"] is True
    assert governed["counts"] == {
        "samples_declared": 204,
        "samples_observed": 204,
        "curves": 455,
        "split_samples": {"holdout": 90, "train": 91, "val": 23},
        "holdout_groups": 72,
    }
    assert governed["holdout"]["locked"] is True
    assert governed["publication_eligible"] is False
    assert governed["legend_label_count"] == 0
    assert governed["ocr_label_count"] == 0
    assert governed["duplicate_summary"]["exact_groups"] == 0
    assert governed["duplicate_summary"]["near_groups"] == 1

    synthetic = lineage["synthetic_training"]
    assert synthetic["sample_count"] == 12000
    assert synthetic["curve_count"] == 44723
    assert synthetic["file_count"] == 125446
    assert synthetic["dataset_digest_matches"] is True
    assert synthetic["data_manifest_hash_matches"] is True

    candidates = real_audit["model_history"]["candidate_training_runs"]["runs"]
    assert all(
        item["dataset_usage_snapshot"]["snapshot_digest_matches"] is True
        for item in candidates
    )
    synthetic_candidates = [
        item for item in candidates if item.get("synthetic_usage_snapshot")
    ]
    assert len(synthetic_candidates) == 1
    assert synthetic_candidates[0]["synthetic_usage_snapshot"]["selected_samples"] == 2000
    assert synthetic_candidates[0]["synthetic_usage_snapshot"]["snapshot_digest_matches"] is True

    bandgap = lineage["bandgap"]
    assert bandgap["train"]["hash_matches_report"] is True
    assert bandgap["test"]["hash_matches_report"] is True
    assert bandgap["split_overlap"] == {"mpid_count": 0, "formula_count": 1}
    assert bandgap["license_status"] == "review_required"
    assert bandgap["test_split_role"] == (
        "existing historical test split; not a newly created independent Holdout"
    )


def test_mlip_weight_is_not_confused_with_validation(real_audit: dict) -> None:
    mlip = real_audit["model_history"]["mlip"]
    assert mlip["weight"]["exists"] is True
    assert mlip["weight"]["hash_matches"] is True
    assert mlip["status"] == "blocked"
    assert mlip["capability_state"] == "requires_external_authorization"
    assert mlip["manifest_registered"] is False
    assert mlip["scientific_verified"] is False
    assert mlip["production_enabled"] is False


def test_reports_and_json_do_not_expose_local_absolute_paths(real_audit: dict) -> None:
    reports = render_reports(real_audit)
    blob = json.dumps(real_audit, ensure_ascii=False) + "\n" + "\n".join(reports.values())
    assert str(PROJECT_ROOT) not in blob
    assert "/root/autodl-tmp" not in blob
    assert re.search(r"<project_root>|<external>/", blob)
    for filename in REPORT_FILENAMES:
        assert filename in reports
        assert len(reports[filename].splitlines()) > 20
    assert "fit=train; select=val" in reports["WP10_0_TRAINING_CONFIG_AUDIT.md"]
    assert "declared_real_weight_mismatch" in reports[
        "WP10_0_TRAINING_CONFIG_AUDIT.md"
    ]
    assert "候选模型资产分发清单" in reports["WP10_0_MODEL_HISTORY_AUDIT.md"]
    assert [
        item["priority"] for item in real_audit["optimization_priorities"]
    ] == ["P0", "P1", "P1", "P1", "P2", "P2", "P2", "P3", "P4"]


def test_writer_creates_verifiable_artifacts_and_refuses_overwrite(
    tmp_path: Path,
) -> None:
    audit_dir = tmp_path / "wp10_0_audit"
    historical_before = {
        path.relative_to(PROJECT_ROOT).as_posix(): (path.stat().st_size, path.stat().st_mtime_ns)
        for path in sorted((PROJECT_ROOT / "docs/audit").rglob("*"))
        if path.is_file()
    }

    result = write_wp10_0_audit(PROJECT_ROOT, audit_dir)
    assert result["ok"] is True
    assert result["release_ready"] is False
    assert (audit_dir / "WP10_0_AUDIT.json").is_file()
    assert (audit_dir / "ARTIFACT_MANIFEST.json").is_file()
    assert (audit_dir / "SHA256SUMS").is_file()
    for filename in REPORT_FILENAMES:
        assert (audit_dir / filename).is_file()

    manifest = json.loads((audit_dir / "ARTIFACT_MANIFEST.json").read_text(encoding="utf-8"))
    assert manifest["artifact_count"] == len(manifest["artifacts"])
    assert all(not str(item["path"]).startswith("/") for item in manifest["artifacts"])
    for item in manifest["artifacts"]:
        candidate = audit_dir / item["path"]
        if not candidate.is_file():
            candidate = PROJECT_ROOT / item["path"]
        assert candidate.is_file(), item["path"]
        assert sha256_file(candidate) == item["sha256"]

    historical_after = {
        path.relative_to(PROJECT_ROOT).as_posix(): (path.stat().st_size, path.stat().st_mtime_ns)
        for path in sorted((PROJECT_ROOT / "docs/audit").rglob("*"))
        if path.is_file()
    }
    assert historical_after == historical_before

    sentinel = audit_dir / "sentinel.txt"
    sentinel.write_text("do not overwrite\n", encoding="utf-8")
    with pytest.raises(FileExistsError):
        write_wp10_0_audit(PROJECT_ROOT, audit_dir)
    assert sentinel.read_text(encoding="utf-8") == "do not overwrite\n"

    output_text = "\n".join(
        path.read_text(encoding="utf-8")
        for path in sorted(audit_dir.iterdir())
        if path.suffix in {".md", ".json", ".txt"}
    )
    assert "/root/autodl-tmp" not in output_text
