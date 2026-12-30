from __future__ import annotations

import json
from pathlib import Path

import pytest

from matcurvs_patch.data_governance.contracts import sha256_file, stable_sha256
from matcurvs_patch.model_optimization.optimization_priority import (
    ACCEPTANCE_FILENAME,
    ARTIFACT_MANIFEST_FILENAME,
    FOCUS_AREA_LABELS,
    PRIORITY_FILENAME,
    REPORT_FILENAME,
    SCORE_WEIGHTS,
    SHA256SUMS_FILENAME,
    build_wp10_2_optimization_priority,
    render_report,
    verify_wp10_2_optimization_priority,
    write_wp10_2_optimization_priority,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def real_priority() -> dict:
    required = (
        PROJECT_ROOT / "docs/audit/wp10_1_baseline_freeze_20261229T114328Z/WP10_1_BASELINE_FREEZE.json",
        PROJECT_ROOT / "data/reports/stage1_matcurvs/error_propagation_baseline.json",
        PROJECT_ROOT / "data/benchmarks/wp9-independent-reference-v1/freeze.json",
        PROJECT_ROOT / "data/governance/matcurvs_l1_stage4_v1/dataset_manifest.json",
    )
    if not all(path.is_file() for path in required):
        pytest.skip("WP10.2 local evidence is not available in this checkout")
    return build_wp10_2_optimization_priority(PROJECT_ROOT)


def test_wp10_2_ranking_is_complete_and_not_a_release(real_priority: dict) -> None:
    assert real_priority["schema_version"] == "mat-ai/wp10.2-optimization-priority/v1"
    assert real_priority["stage"] == "WP10.2"
    assert real_priority["status"] == "planning_complete"
    assert real_priority["validation_results"]["errors"] == []

    acceptance = real_priority["acceptance"]
    assert acceptance["wp10_2_optimization_priority_complete"] is True
    assert acceptance["priority_ranking_generated"] is True
    assert acceptance["training_executed"] is False
    assert acceptance["inference_executed"] is False
    assert acceptance["model_promotion_allowed"] is False
    assert acceptance["wp10_3_started"] is False
    assert acceptance["g7_ready"] is False
    assert acceptance["release_ready"] is False
    assert acceptance["historical_reports_overwritten"] is False

    ranked = real_priority["ranked_priorities"]
    assert len(ranked) == 8
    assert [item["rank"] for item in ranked] == list(range(1, 9))
    scores = [item["planning_score"] for item in ranked]
    assert scores == sorted(scores, reverse=True)
    assert ranked[0]["priority_id"] == "instance_separation"
    assert ranked[1]["priority_id"] == "curve_count_and_auto_k"

    for item in ranked:
        assert set(item["score_components_0_to_5"]) == set(SCORE_WEIGHTS)
        assert abs(sum(item["score_weights"].values()) - 1.0) < 1e-9
        assert item["evidence"]
        assert item["hard_gates"]
        assert item["side_effects_to_guard"]
        assert item["impact_path"]
        assert item["execution_state"] == "planning_only"
        assert item["training_allowed_now"] is False
        assert item["promotion_allowed_now"] is False
        assert item["experiment_executed"] is False


def test_all_eight_focus_areas_are_ranked(real_priority: dict) -> None:
    focus = real_priority["focus_area_map"]
    assert set(focus) == set(FOCUS_AREA_LABELS)
    assert all(item["covered"] is True for item in focus.values())
    assert all(item["priority_id"] for item in focus.values())
    assert all(item["priority_rank"] for item in focus.values())


def test_priority_uses_multiple_evidence_dimensions(real_priority: dict) -> None:
    assert real_priority["scoring_method"]["weights"] == SCORE_WEIGHTS
    assert "not probability or accuracy" in real_priority["scoring_method"]["scale"]
    for priority_id, contract in real_priority["metric_and_gate_contract"].items():
        assert contract["required_metrics"], priority_id
        assert contract["guard_metrics"], priority_id
        assert contract["rule"], priority_id
        assert contract["claim_ceiling"], priority_id

    count = next(
        item
        for item in real_priority["ranked_priorities"]
        if item["priority_id"] == "curve_count_and_auto_k"
    )
    basis = count["score_basis"]
    assert basis["wp9_count_error_panel_rate"] == pytest.approx(35 / 90)
    assert basis["wp9_exact_minus_over_panel_lr05"] == pytest.approx(
        0.7775757575757576 - 0.308641975308642
    )
    assert any("Exact-K" in gate and "ECE" in gate for gate in count["hard_gates"])


def test_evidence_binding_matches_wp10_1_and_wp9(real_priority: dict) -> None:
    binding = real_priority["baseline_binding"]
    assert binding["content_digest"] == (
        "916d5f3f9a94e3377bc7101e087675d763442415539e472ce51d3753f146bb87"
    )
    assert binding["content_digest_verified"] is True
    assert binding["candidate_baseline_frozen"] is True
    assert binding["release_ready"] is False

    propagation = real_priority["evidence_summary"]["error_propagation"]
    assert propagation["auto_k"]["panels"] == 90
    assert propagation["auto_k"]["exact_count_panels"] == 55
    assert propagation["auto_k"]["count_error_panels"] == 35
    assert propagation["by_count_direction"]["over"]["panels"] == 27
    assert propagation["by_count_direction"]["over"]["panel_lr05"] == pytest.approx(
        0.308641975308642
    )

    governed = real_priority["evidence_summary"]["governed_data_readiness"]
    assert governed["sample_count"] == 204
    assert governed["curve_count"] == 455
    assert governed["split_counts"] == {"holdout": 90, "train": 91, "val": 23}
    assert governed["legend_label_count"] == 0
    assert governed["ocr_label_count"] == 0
    assert governed["historical_holdout_reuse_allowed"] is False

    reference = real_priority["evidence_summary"]["wp9_reference_benchmark"]
    assert reference["freeze_validation"]["ok"] is True
    assert reference["synthetic_ground_truth"]["samples"] == 45
    assert reference["synthetic_ground_truth"]["curves"] == 154
    assert reference["external_reference"]["claim_ceiling"] == "agreement_only"
    assert reference["real_world_consistency"]["materialized"] is False
    assert reference["human_gold"]["materialized"] is False
    assert reference["g7_ready"] is False
    assert reference["release_ready"] is False

    fusion = real_priority["evidence_summary"]["evidence_fusion"]
    assert fusion["eligible_for_training"] is False
    assert fusion["eligible_for_holdout_evaluation"] is False


def test_report_is_readable_and_omits_local_absolute_paths(real_priority: dict) -> None:
    report = render_report(real_priority)
    blob = json.dumps(real_priority, ensure_ascii=False) + "\n" + report
    assert str(PROJECT_ROOT) not in blob
    assert "/root/autodl-tmp" not in blob
    assert "WP10.2 优化优先级" in report
    assert "Instance Separation" in report
    assert "Curve Count" in report
    assert "False Merge" in report
    assert "training_executed=False" in report
    assert "release_ready=False" in report
    assert "不是统计概率" in report


def test_writer_builds_verifiable_artifacts_and_refuses_overwrite(
    tmp_path: Path,
) -> None:
    audit_dir = tmp_path / "wp10_2_priority"
    historical_before = {
        path.relative_to(PROJECT_ROOT).as_posix(): (
            path.stat().st_size,
            path.stat().st_mtime_ns,
        )
        for path in sorted((PROJECT_ROOT / "docs/audit").rglob("*"))
        if path.is_file()
    }

    result = write_wp10_2_optimization_priority(PROJECT_ROOT, audit_dir)
    assert result["ok"] is True
    assert result["wp10_2_optimization_priority_complete"] is True
    assert result["top_priority"] == "instance_separation"
    assert result["wp10_3_started"] is False
    assert result["release_ready"] is False
    for filename in (
        PRIORITY_FILENAME,
        REPORT_FILENAME,
        ACCEPTANCE_FILENAME,
        ARTIFACT_MANIFEST_FILENAME,
        SHA256SUMS_FILENAME,
    ):
        assert (audit_dir / filename).is_file(), filename

    verification = verify_wp10_2_optimization_priority(PROJECT_ROOT, audit_dir)
    assert verification["ok"] is True, verification["errors"]
    assert verification["checked_sources"] >= 20
    assert verification["checked_artifacts"] >= 4

    priority = json.loads((audit_dir / PRIORITY_FILENAME).read_text(encoding="utf-8"))
    assert stable_sha256(
        {key: value for key, value in priority.items() if key != "content_digest"}
    ) == priority["content_digest"]
    assert not any(
        str(item.get("path", "")).startswith("/")
        for item in priority["source_refs"]
    )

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
        write_wp10_2_optimization_priority(PROJECT_ROOT, audit_dir)
    assert sentinel.read_text(encoding="utf-8") == "do not overwrite\n"


def test_verifier_detects_content_and_artifact_drift(tmp_path: Path) -> None:
    audit_dir = tmp_path / "wp10_2_drift"
    result = write_wp10_2_optimization_priority(PROJECT_ROOT, audit_dir)
    assert result["ok"] is True

    priority_path = audit_dir / PRIORITY_FILENAME
    payload = json.loads(priority_path.read_text(encoding="utf-8"))
    payload["status"] = "tampered"
    priority_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    verification = verify_wp10_2_optimization_priority(PROJECT_ROOT, audit_dir)
    assert verification["ok"] is False
    assert "priority_content_digest_mismatch" in verification["errors"]
    assert any(error.startswith("artifact_sha256_mismatch:") for error in verification["errors"])


def test_verifier_detects_source_binding_drift_without_touching_project(
    tmp_path: Path,
) -> None:
    audit_dir = tmp_path / "wp10_2_source_drift"
    result = write_wp10_2_optimization_priority(PROJECT_ROOT, audit_dir)
    assert result["ok"] is True

    priority_path = audit_dir / PRIORITY_FILENAME
    payload = json.loads(priority_path.read_text(encoding="utf-8"))
    payload["source_refs"][0]["sha256"] = "0" * 64
    payload["content_digest"] = stable_sha256(
        {key: value for key, value in payload.items() if key != "content_digest"}
    )
    priority_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    verification = verify_wp10_2_optimization_priority(PROJECT_ROOT, audit_dir)
    assert verification["ok"] is False
    assert any(
        error.startswith("source_sha256_mismatch:")
        for error in verification["errors"]
    )
