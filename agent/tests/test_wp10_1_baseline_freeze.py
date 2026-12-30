from __future__ import annotations

import json
from pathlib import Path

import pytest

from matcurvs_patch.data_governance.contracts import sha256_file
from matcurvs_patch.model_optimization.baseline_freeze import (
    ENVIRONMENT_FILENAME,
    FREEZE_FILENAME,
    REPORT_FILENAME,
    build_wp10_1_baseline_freeze,
    render_report,
    verify_frozen_artifact_entries,
    verify_wp10_1_baseline_freeze,
    write_wp10_1_baseline_freeze,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def real_freeze() -> dict:
    required = (
        PROJECT_ROOT / "data/governance/matcurvs_l1_stage4_v1/dataset_manifest.json",
        PROJECT_ROOT / "data/benchmarks/wp9-independent-reference-v1/freeze.json",
        PROJECT_ROOT / "training_runs/l1_foreground_20261210/mask2foremer_l1_q12_d3_h256_best.pt",
        PROJECT_ROOT / "deploy/model_assets.manifest.json",
    )
    if not all(path.is_file() for path in required):
        pytest.skip("WP10.1 local evidence is not available in this checkout")
    return build_wp10_1_baseline_freeze(PROJECT_ROOT)


def test_candidate_freeze_is_bounded_and_not_a_release(real_freeze: dict) -> None:
    assert real_freeze["schema_version"] == "mat-ai/wp10.1-candidate-baseline-freeze/v1"
    assert real_freeze["stage"] == "WP10.1"
    assert real_freeze["baseline_status"] == "scoped_candidate_baseline_frozen"
    assert real_freeze["verification"]["errors"] == []
    assert real_freeze["verification"]["all_required_artifacts_present"] is True
    assert real_freeze["verification"]["active_model_assets_resolved_and_hashed"] is True

    acceptance = real_freeze["acceptance"]
    assert acceptance["wp10_1_baseline_freeze_complete"] is True
    assert acceptance["candidate_baseline_frozen"] is True
    assert acceptance["repeatability_readiness_verified"] is True
    assert acceptance["actual_repeated_inference_verified"] is False
    assert acceptance["human_gold_evaluation_complete"] is False
    assert acceptance["g7_ready"] is False
    assert acceptance["scientific_validation_complete"] is False
    assert acceptance["release_ready"] is False
    assert acceptance["model_promotion_allowed"] is False
    assert acceptance["wp10_2_started"] is False
    assert acceptance["historical_reports_overwritten"] is False

    boundary = real_freeze["boundary"]
    for key in (
        "human_gold_evaluation_complete",
        "scientific_validation_complete",
        "g7_ready",
        "release_ready",
        "model_promotion_allowed",
        "historical_round2_holdout_reused",
        "historical_stage4_holdout_reused_for_new_evaluation",
        "training_executed",
        "inference_executed",
        "model_weights_modified",
        "dataset_modified",
        "service_started_or_stopped",
        "external_download",
        "dependency_install",
        "git_write_operations",
        "formal_release_manifest_created",
    ):
        assert boundary[key] is False, key


def test_model_assets_are_bound_without_hiding_path_fallbacks(real_freeze: dict) -> None:
    assets = real_freeze["model_assets"]
    foreground = assets["project-foreground-hybrid"]
    embedding = assets["project-instance-router"]
    axis = assets["matcurvs-axis-yolo"]
    legend = assets["matcurvs-legend-yolo"]
    evidence = assets["evidence-fusion-ranker-v3"]

    assert foreground["primary_path_exists"] is False
    assert foreground["fallback_used"] is True
    assert foreground["chosen_path"] == (
        "training_runs/l1_foreground_20261210/"
        "mask2foremer_l1_q12_d3_h256_best.pt"
    )
    assert foreground["sha256_matches_manifest"] is True
    assert embedding["primary_path_exists"] is False
    assert embedding["fallback_used"] is True
    assert embedding["chosen_path"] == (
        "training_runs/embedding_mix725_v2_1e/embedding_best.pt"
    )
    assert embedding["sha256_matches_manifest"] is True
    assert axis["chosen_path"] == "models/axisLine.pt"
    assert axis["path_checks"][0]["symlink"] is True
    assert axis["path_checks"][0]["symlink_scope"] == "outside_project"
    assert axis["sha256_matches_manifest"] is True
    assert legend["chosen_path"] == "models/legend.pt"
    assert legend["path_checks"][0]["symlink_scope"] == "outside_project"

    assert evidence["active_baseline_component"] is False
    assert all(
        item["freeze_use"] == "baseline_reproducibility_only"
        and item["production_release_approved"] is False
        for item in assets.values()
    )

    components = {
        item["task_id"]: item for item in real_freeze["baseline_components"]
    }
    assert components["foreground"]["status"] == "resolved_candidate_baseline"
    assert components["foreground"]["postprocessing_parameters"]["threshold"] == 0.5
    assert components["curve_tracking"]["postprocessing_parameters"]["mode"] == "oracle_k"
    assert components["curve_count"]["postprocessing_parameters"]["mode"] == "auto_k"
    assert components["axis_calibration"]["inference_parameters"]["axis_device"] == "cpu"
    assert components["evidence_fusion"]["status"] == "inactive_deterministic_fallback"


def test_data_reference_and_environment_bindings_keep_claim_boundaries(
    real_freeze: dict,
) -> None:
    governed = real_freeze["data_versions"]["governed_matcurvs_stage4"]
    assert governed["dataset_version"] == "stage4-v1"
    assert governed["sample_count"] == 204
    assert governed["curve_count"] == 455
    assert governed["split_counts"] == {"holdout": 90, "train": 91, "val": 23}
    assert governed["dataset_digest"] == (
        "af1ac893595fbf99121da1281584bcb84911cf8a56d88bec3f70826294a9eeb5"
    )
    assert governed["validation"]["ok"] is True
    assert governed["usage_policy"]["historical_holdout_new_evaluation_allowed"] is False

    synthetic = real_freeze["data_versions"]["synthetic_training_12k"]
    assert synthetic["sample_count"] == 12000
    assert synthetic["curve_count"] == 44723
    assert synthetic["generator_seed"] == 42
    assert synthetic["dataset_digest_matches"] is True
    assert synthetic["manifest_hash_matches"] is True
    assert synthetic["usage_policy"]["evaluation_reference_allowed"] is False

    reference = real_freeze["reference_benchmark"]
    assert reference["benchmark_id"] == "wp9-independent-reference-v1"
    assert reference["benchmark_version"] == "1.0.0"
    assert reference["freeze_sha256"] == (
        "5fc3298f35faa46aaa2c5bbd8b645e2e8ce3be2187fb8243a14b8dfd2a8b06e2"
    )
    assert reference["freeze_verification"]["ok"] is True
    assert reference["human_gold_materialized"] is False
    assert reference["real_world_consistency_materialized"] is False
    assert reference["synthetic_split_counts"] == {
        "test": 6,
        "train": 27,
        "validation": 12,
    }
    assert reference["evidence_and_claim_policy"]["external_reference"] == "agreement_only"

    environment = real_freeze["environment_binding"]
    assert set(environment["profiles"]) == {
        "agent_cpu",
        "agent_cu124",
        "paddleocr",
        "plottracer",
    }
    assert environment["all_profiles_verified_clean_rebuild"] is True
    assert environment["all_lock_hashes_verified"] is True
    assert environment["live_environment_reprobe_performed"] is False
    assert real_freeze["seeds"]["governed_split_seed"] == 42
    assert real_freeze["seeds"]["wp9_synthetic_reference_root_seed"] == 20261229


def test_reports_and_manifest_do_not_expose_local_absolute_paths(
    real_freeze: dict,
) -> None:
    report = render_report(real_freeze)
    blob = json.dumps(real_freeze, ensure_ascii=False) + "\n" + report
    assert str(PROJECT_ROOT) not in blob
    assert "/root/autodl-tmp" not in blob
    assert "human_gold_evaluation_complete=false" in report
    assert "g7_ready=false" in report
    assert "release_ready=false" in report
    assert "Scoped Candidate Baseline" in report
    assert "历史 Round 2 Holdout 未复用" in report
    assert all(
        not str(item["path"]).startswith("/")
        for item in real_freeze["frozen_artifacts"]
    )


def test_writer_builds_verifiable_artifacts_and_refuses_overwrite(
    tmp_path: Path,
) -> None:
    audit_dir = tmp_path / "wp10_1_freeze"
    historical_before = {
        path.relative_to(PROJECT_ROOT).as_posix(): (
            path.stat().st_size,
            path.stat().st_mtime_ns,
        )
        for path in sorted((PROJECT_ROOT / "docs/audit").rglob("*"))
        if path.is_file()
    }

    result = write_wp10_1_baseline_freeze(PROJECT_ROOT, audit_dir)
    assert result["ok"] is True
    assert result["candidate_baseline_frozen"] is True
    assert result["release_ready"] is False
    for filename in (
        FREEZE_FILENAME,
        REPORT_FILENAME,
        ENVIRONMENT_FILENAME,
        "WP10_1_ACCEPTANCE.json",
        "ARTIFACT_MANIFEST.json",
        "SHA256SUMS",
    ):
        assert (audit_dir / filename).is_file(), filename

    verification = verify_wp10_1_baseline_freeze(PROJECT_ROOT, audit_dir)
    assert verification["ok"] is True, verification["errors"]
    assert verification["checked_artifacts"] > 50

    artifact_manifest = json.loads(
        (audit_dir / "ARTIFACT_MANIFEST.json").read_text(encoding="utf-8")
    )
    assert artifact_manifest["artifact_count"] == len(artifact_manifest["artifacts"])
    for item in artifact_manifest["artifacts"]:
        assert not item["path"].startswith("/")
        candidate = audit_dir / item["path"]
        if not candidate.is_file():
            candidate = PROJECT_ROOT / item["path"]
        assert candidate.is_file(), item["path"]
        assert sha256_file(candidate) == item["sha256"]

    historical_after = {
        path.relative_to(PROJECT_ROOT).as_posix(): (
            path.stat().st_size,
            path.stat().st_mtime_ns,
        )
        for path in sorted((PROJECT_ROOT / "docs/audit").rglob("*"))
        if path.is_file()
    }
    assert historical_after == historical_before

    sentinel = audit_dir / "sentinel.txt"
    sentinel.write_text("do not overwrite\n", encoding="utf-8")
    with pytest.raises(FileExistsError):
        write_wp10_1_baseline_freeze(PROJECT_ROOT, audit_dir)
    assert sentinel.read_text(encoding="utf-8") == "do not overwrite\n"


def test_artifact_verifier_detects_drift_without_modifying_files(
    tmp_path: Path,
) -> None:
    sample = tmp_path / "sample.txt"
    sample.write_text("original\n", encoding="utf-8")
    manifest = {
        "frozen_artifacts": [{
            "path": "sample.txt",
            "bytes": sample.stat().st_size,
            "sha256": sha256_file(sample),
        }]
    }
    before = sample.read_bytes()
    assert verify_frozen_artifact_entries(tmp_path, manifest)["ok"] is True

    sample.write_text("changed\n", encoding="utf-8")
    drift = verify_frozen_artifact_entries(tmp_path, manifest)
    assert drift["ok"] is False
    assert any("artifact_sha256_mismatch" in error for error in drift["errors"])
    assert any("artifact_size_mismatch" in error for error in drift["errors"])
    assert before != sample.read_bytes()
