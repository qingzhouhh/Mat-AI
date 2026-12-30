from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from matcurvs_patch.data_governance.contracts import stable_sha256
from matcurvs_patch.data_governance.phase3_governance import (
    build_phase3_governance_view,
    evaluate_component_permissions,
    input_fingerprints,
    summarize_split_governance,
)


ROOT = Path(__file__).resolve().parents[2]
APPROVAL = {
    "approver": "phase3-test-reviewer",
    "timestamp": "2026-12-30T00:00:00Z",
    "scope": "isolated test only",
    "evidence_id": "evidence://phase3-test",
}


@pytest.fixture(scope="module")
def phase3_view() -> dict:
    return build_phase3_governance_view(ROOT)


def _all_decisions(
    *,
    local_only: bool = True,
    internal_research: bool = True,
    internal_production: bool = True,
    external_exposure: bool = True,
) -> dict:
    flags = {
        "local_only": local_only,
        "internal_research": internal_research,
        "internal_production": internal_production,
        "external_exposure": external_exposure,
    }
    return {
        level: {
            "access_level": level,
            "allowed": allowed,
            "reason": "test_decision",
            "evidence_refs": ["evidence://phase3-test"],
        }
        for level, allowed in flags.items()
    }


def _reviewed_component() -> dict:
    return {
        "asset_component": "test_component",
        "scope": "isolated component test",
        "license": "CC-BY-4.0",
        "download_allowed": "allowed_with_conditions",
        "training_allowed": "allowed",
        "evaluation_allowed": "allowed",
        "commercial_use": "allowed_with_conditions",
        "redistribution": "allowed_with_conditions",
        "image_rights": "not_applicable",
        "attribution": "required",
        "review_status": "reviewed",
        "evidence_ids": ["evidence-1"],
        "internal_research_approval": deepcopy(APPROVAL),
        "internal_production_allowed": True,
        "service_exposure_approval": deepcopy(APPROVAL),
        "external_exposure_allowed": True,
    }


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def test_actual_permission_matrix_fails_closed_and_preserves_component_boundaries(
    phase3_view: dict,
) -> None:
    permission = phase3_view["permission_registry_view"]
    summary = permission["summary"]
    approval = permission["external_source_approval_audit"]

    assert phase3_view["input_load_errors"] == []
    assert permission["review_contract"]["ok"] is True
    assert permission["registry_contract"]["ok"] is True
    assert summary == {
        "required_external_source_count": 3,
        "registry_source_count": 17,
        "reviewed_external_source_count": 3,
        "component_count": 12,
        "reviewed_component_count": 5,
        "pending_component_count": 7,
        "local_audit_only_component_count": 5,
        "internal_research_allowed_component_count": 0,
        "internal_production_allowed_component_count": 0,
        "external_exposure_allowed_component_count": 0,
        "registry_component_alignment_ok": True,
    }
    assert approval["source_service_exposure_approval_count"] == 0
    assert approval["component_service_exposure_approval_count"] == 0
    assert approval["production_or_external_approved_components"] == []
    assert approval["approved_internal_research_components"] == []
    assert approval["registry_alignment_errors"] == []

    rows = {
        (row["dataset_id"], row["asset_component"]): row
        for row in permission["component_permission_matrix"]
    }
    assert len(rows) == 12
    assert rows[("jarvis", "jarvis_dft_3d_json")]["highest_allowed_level"] == (
        "local_only"
    )
    for component in ("jarvis_stm_images", "jarvis_raw_calculation_archives"):
        row = rows[("jarvis", component)]
        assert row["review_status"] == "pending_review"
        assert row["highest_allowed_level"] is None
        assert all(
            item["allowed"] is False
            for item in row["access_decisions"].values()
        )

    for component in (
        "core_summary_and_property_api_records",
        "gnome_subset",
        "aws_raw_calculation_files",
    ):
        row = rows[("materials_project", component)]
        assert row["highest_allowed_level"] is None
        assert all(
            item["allowed"] is False
            for item in row["access_decisions"].values()
        )

    curve_csv = rows[("starrydata2", "curve_points_csv")]
    assert curve_csv["highest_allowed_level"] == "local_only"
    assert curve_csv["raw_rights"]["training_allowed"] == (
        "allowed_with_conditions"
    )
    assert curve_csv["access_decisions"]["internal_research"]["allowed"] is False
    assert curve_csv["evidence_ceiling"] == (
        "external_numeric_agreement_only_not_image_truth"
    )
    assert rows[("starrydata2", "raw_paper_images")]["highest_allowed_level"] is None
    assert rows[("starrydata2", "standalone_manual_annotations")][
        "highest_allowed_level"
    ] is None
    assert phase3_view["policy"]["storage_policy"] == {
        "logical_projection_only": True,
        "second_permission_registry_created": False,
        "second_dataset_store_created": False,
        "existing_stores_preserved": True,
        "access_levels_modified": False,
    }


def test_unknown_component_permission_denies_every_access_level() -> None:
    unknown = {
        "asset_component": "unreviewed_component",
        "license": "unknown",
        "training_allowed": "unknown",
        "evaluation_allowed": "unknown",
        "redistribution": "unknown",
        "image_rights": "unknown",
        "review_status": "pending_review",
        "evidence_ids": ["unverified-pending"],
    }
    result = evaluate_component_permissions(
        "example_source",
        unknown,
        source_license_verified=False,
        source_decisions=_all_decisions(
            internal_research=False,
            internal_production=False,
            external_exposure=False,
        ),
    )

    assert result["highest_allowed_level"] is None
    assert all(
        decision["allowed"] is False
        for decision in result["access_decisions"].values()
    )
    assert "component_review_status:pending_review" in result["promotion_blockers"]


def test_approved_component_requires_complete_source_and_component_approval() -> None:
    component = _reviewed_component()
    approved = evaluate_component_permissions(
        "example_source",
        component,
        source_license_verified=True,
        source_decisions=_all_decisions(),
    )
    assert approved["highest_allowed_level"] == "external_exposure"
    assert all(
        decision["allowed"] is True
        for decision in approved["access_decisions"].values()
    )

    incomplete = deepcopy(component)
    incomplete["service_exposure_approval"] = {"approver": "only-one-field"}
    denied = evaluate_component_permissions(
        "example_source",
        incomplete,
        source_license_verified=True,
        source_decisions=_all_decisions(),
    )
    assert denied["access_decisions"]["internal_production"]["allowed"] is False
    assert denied["access_decisions"]["external_exposure"]["allowed"] is False
    assert "component_service_exposure_approval_missing" in denied[
        "promotion_blockers"
    ]

    source_denied = evaluate_component_permissions(
        "example_source",
        component,
        source_license_verified=True,
        source_decisions=_all_decisions(
            internal_research=False,
            internal_production=False,
            external_exposure=False,
        ),
    )
    assert source_denied["access_decisions"]["local_only"]["allowed"] is True
    assert source_denied["highest_allowed_level"] == "local_only"


def test_split_summary_detects_paper_group_leakage_and_holdout_mismatch() -> None:
    split_manifest = {
        "dataset_version": "fixture-v1",
        "group_key": "paper_id",
        "sample_ids_by_split": {
            "train": ["s1"],
            "val": ["s2"],
            "holdout": ["s3"],
        },
        "group_ids_by_split": {
            "train": ["paper_a"],
            "val": ["paper_b"],
            "holdout": ["paper_c"],
        },
    }
    dataset_manifest = {"dataset_version": "fixture-v1"}
    holdout_lock = {
        "dataset_version": "fixture-v1",
        "group_key": "paper_id",
        "locked_sample_ids": ["s3"],
        "locked_group_ids": ["paper_c"],
    }
    valid = summarize_split_governance(
        split_manifest,
        holdout_lock,
        dataset_manifest,
    )
    assert valid["group_isolation_ok"] is True
    assert valid["holdout_lock_consistent"] is True

    leaked = deepcopy(split_manifest)
    leaked["group_ids_by_split"]["val"].append("paper_a")
    leak_report = summarize_split_governance(
        leaked,
        holdout_lock,
        dataset_manifest,
    )
    assert leak_report["group_isolation_ok"] is False
    assert leak_report["cross_split_group_leakage_count"] == 1
    assert leak_report["group_overlaps"] == {"paper_a": ["train", "val"]}

    wrong_lock = deepcopy(holdout_lock)
    wrong_lock["locked_sample_ids"] = []
    lock_report = summarize_split_governance(
        split_manifest,
        wrong_lock,
        dataset_manifest,
    )
    assert lock_report["holdout_lock_checks"][
        "locked_sample_ids_match_split"
    ] is False
    assert lock_report["holdout_lock_consistent"] is False


def test_actual_governance_and_benchmark_freeze_are_verified(
    phase3_view: dict,
) -> None:
    versioning = phase3_view["version_and_freeze_governance"]
    governance = versioning["governance_dataset_audit"]
    benchmark = versioning["independent_reference_benchmark_audit"]

    assert governance["governance_bundle_valid"] is True
    assert governance["dataset"]["sample_count"] == 204
    assert governance["dataset"]["split_counts"] == {
        "holdout": 90,
        "train": 91,
        "val": 23,
    }
    assert governance["paper_group_governance"]["group_key"] == "paper_id"
    assert governance["paper_group_governance"][
        "cross_split_group_leakage_count"
    ] == 0
    assert governance["paper_group_governance"]["holdout_lock_consistent"] is True
    assert governance["paper_group_governance"]["automatic_duplicate_deletion"] is False
    assert governance["validation_report"]["ok"] is True

    assert benchmark["freeze_verified"] is True
    assert benchmark["benchmark_id"] == "wp9-independent-reference-v1"
    assert benchmark["freeze"]["file_count"] == 500
    assert benchmark["freeze"]["external_binding_count"] == 13
    assert benchmark["split_governance"]["cross_split_leakage_zero"] is True
    assert benchmark["split_governance"][
        "historical_round2_holdout_reused"
    ] is False
    assert benchmark["source_and_license"]["contract_refs"]["ok"] is True
    assert benchmark["epistemic_boundaries"] == {
        "g7_ready": False,
        "scientifically_verified": False,
        "release_ready": False,
        "benchmark_build_is_not_scientific_validation": True,
    }


def test_benchmark_freeze_tamper_is_detected(tmp_path: Path) -> None:
    project_root = tmp_path / "project"
    benchmark = project_root / "data/benchmarks/fixture-benchmark"
    benchmark.mkdir(parents=True)
    contract_file = project_root / "configs/contract.json"
    _write_json(contract_file, {"fixture": True})
    contract_sha = hashlib.sha256(contract_file.read_bytes()).hexdigest()

    _write_json(
        benchmark / "manifest.json",
        {
            "schema_version": "mat-ai/wp9-reference-benchmark-manifest/v1",
            "benchmark_id": "fixture-benchmark",
            "benchmark_version": "1.0.0",
            "g7_policy": {"g7_ready": False},
            "historical_round2_holdout_reused": False,
            "scientifically_verified": False,
            "release_ready": False,
        },
    )
    _write_json(
        benchmark / "split_manifest.json",
        {
            "synthetic": {
                "cross_split_leakage": {
                    "scenario": 0,
                    "scenario_family": 0,
                    "parameter_family": 0,
                }
            },
            "historical_round2_holdout": {"allowed": False, "reused": False},
            "external_reference": {"split": "reference_only_not_training"},
            "real_world_consistency": {
                "sample_count": 0,
                "split": "blocked_not_materialized",
            },
            "group_keys": ["scenario"],
        },
    )
    _write_json(
        benchmark / "source_and_license.json",
        {
            "human_gold_contracts_preserved": True,
            "historical_holdout_reused": False,
            "human_gold_contract_refs": [{
                "path": "configs/contract.json",
                "sha256": contract_sha,
                "bytes": contract_file.stat().st_size,
                "exists": True,
            }],
        },
    )
    payload = benchmark / "payload.txt"
    payload.write_text("original\n", encoding="utf-8")
    files = []
    for path in sorted(benchmark.rglob("*")):
        if not path.is_file() or path.name == "freeze.json":
            continue
        files.append({
            "path": path.relative_to(benchmark).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        })
    root_digest = stable_sha256({"files": files, "external_bindings": []})
    _write_json(
        benchmark / "freeze.json",
        {
            "schema_version": "mat-ai/wp9-benchmark-freeze/v1",
            "benchmark_id": "fixture-benchmark",
            "benchmark_version": "1.0.0",
            "frozen_at": "2026-12-30T00:00:00Z",
            "file_count": len(files),
            "external_binding_count": 0,
            "files": files,
            "external_bindings": [],
            "root_digest": root_digest,
            "historical_holdout_reused": False,
        },
    )

    from matcurvs_patch.data_governance.phase3_governance import (
        audit_frozen_benchmark,
    )

    verified = audit_frozen_benchmark(benchmark, project_root=project_root)
    assert verified["freeze_verified"] is True

    payload.write_text("tampered\n", encoding="utf-8")
    tampered = audit_frozen_benchmark(benchmark, project_root=project_root)
    assert tampered["freeze_verified"] is False
    assert any("hash_mismatch:payload.txt" in item for item in tampered["validation"]["errors"])


def test_phase3_view_is_read_only_for_existing_inputs() -> None:
    before = input_fingerprints(ROOT)
    build_phase3_governance_view(ROOT, generated_at="2026-12-30T00:00:00Z")
    after = input_fingerprints(ROOT)

    assert before == after
    assert all(item["exists"] is True for item in after)
    assert all(len(str(item["sha256"])) == 64 for item in after)


def test_phase3_generator_check_mode_passes() -> None:
    result = subprocess.run(
        [sys.executable, "scripts/build_roadmap_phase3.py", "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr + result.stdout
    assert "ROADMAP_PHASE3_CHECK=passed" in result.stdout
