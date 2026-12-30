from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import tempfile

from matcurvs_patch.data_governance.asset_registry import (
    EXTERNAL_DATASET_REGISTRY_SCHEMA,
)
from matcurvs_patch.data_governance.contracts import read_json
from matcurvs_patch.data_governance.external_source_review import (
    EXTERNAL_SOURCE_REVIEW_SCHEMA,
    REQUIRED_SOURCE_IDS,
    build_stage9_2_1_reports,
    merge_external_source_reviews_into_registry,
    validate_external_source_reviews,
    verify_protected_baselines,
    write_stage9_2_1_reports,
)


ROOT = Path(__file__).resolve().parents[2]
REVIEWS_PATH = ROOT / "configs" / "data_governance" / "external_source_reviews.v1.json"
REGISTRY_PATH = (
    ROOT
    / "data"
    / "external"
    / "registry"
    / "external_dataset_registry.json"
)


def _reviews() -> dict:
    return read_json(REVIEWS_PATH)


def _components(payload: dict, source_id: str) -> dict[str, dict]:
    source = next(item for item in payload["sources"] if item["dataset_id"] == source_id)
    return {
        item["asset_component"]: item for item in source["rights_components"]
    }


def test_review_contract_covers_three_sources_and_keeps_rights_separate() -> None:
    payload = _reviews()
    result = validate_external_source_reviews(payload)

    assert payload["schema_version"] == EXTERNAL_SOURCE_REVIEW_SCHEMA
    assert result["ok"] is True
    assert tuple(result["source_map"]) == REQUIRED_SOURCE_IDS
    for source in payload["sources"]:
        for field in (
            "download_allowed",
            "training_allowed",
            "evaluation_allowed",
            "commercial_use",
            "redistribution",
            "image_rights",
        ):
            assert field in source
        assert source["review_evidence"]

    mp = _components(payload, "materials_project")
    assert mp["core_summary_and_property_api_records"]["download_allowed"] == (
        "allowed_with_conditions"
    )
    assert mp["core_summary_and_property_api_records"]["training_allowed"] == (
        "pending_review"
    )
    assert mp["gnome_subset"]["commercial_use"] == "restricted_non_commercial"

    starry = _components(payload, "starrydata2")
    assert starry["curve_points_csv"]["training_allowed"] == "allowed_with_conditions"
    assert starry["raw_paper_images"]["image_rights"] == "pending_review"
    assert starry["standalone_manual_annotations"]["training_allowed"] == "pending_review"
    sample_field = next(
        item
        for item in next(
            source
            for source in payload["sources"]
            if source["dataset_id"] == "starrydata2"
        )["field_schema"]
        if item["field"] == "sample_id"
    )
    assert "(SID, sample_id)" in sample_field["semantics"]

    jarvis = _components(payload, "jarvis")
    assert jarvis["jarvis_dft_3d_json"]["training_allowed"] == "allowed_with_conditions"
    assert jarvis["jarvis_stm_images"]["image_rights"] == "pending_review"
    assert jarvis["jarvis_raw_calculation_archives"]["training_allowed"] == (
        "pending_review"
    )


def test_unknown_or_unreviewed_rights_cannot_be_upgraded_to_allowed() -> None:
    payload = deepcopy(_reviews())
    starry = _components(payload, "starrydata2")
    starry["raw_paper_images"]["training_allowed"] = "allowed_with_conditions"
    result = validate_external_source_reviews(payload)
    assert result["ok"] is False
    assert any("must remain pending" in error for error in result["errors"])

    payload = deepcopy(_reviews())
    mp = _components(payload, "materials_project")
    mp["core_summary_and_property_api_records"]["redistribution"] = (
        "allowed_with_conditions"
    )
    result = validate_external_source_reviews(payload)
    assert result["ok"] is False
    assert any("redistribution must remain pending" in error for error in result["errors"])


def test_registry_update_reuses_schema_and_changes_only_three_records() -> None:
    reviews = _reviews()
    validation = validate_external_source_reviews(reviews)
    base = read_json(REGISTRY_PATH)
    base_records = {record["dataset_id"]: deepcopy(record) for record in base["records"]}

    updated = merge_external_source_reviews_into_registry(
        base,
        reviews,
        validation=validation,
    )

    assert updated["ok"] is True
    assert updated["schema_version"] == EXTERNAL_DATASET_REGISTRY_SCHEMA
    assert base["schema_version"] == EXTERNAL_DATASET_REGISTRY_SCHEMA
    assert updated["record_count"] == base["record_count"] == 17
    assert updated["download_enabled"] is False
    updated_records = {record["dataset_id"]: record for record in updated["records"]}
    for dataset_id in REQUIRED_SOURCE_IDS:
        record = updated_records[dataset_id]
        assert record["download_executed"] is False
        assert record["rights_components"]
        assert record["review_evidence"]
    for dataset_id, record in base_records.items():
        if dataset_id not in REQUIRED_SOURCE_IDS:
            assert updated_records[dataset_id] == record


def test_reports_write_to_isolated_paths_without_download_or_release() -> None:
    reviews = _reviews()
    validation = validate_external_source_reviews(reviews)
    base = read_json(REGISTRY_PATH)
    updated = merge_external_source_reviews_into_registry(
        base,
        reviews,
        validation=validation,
    )
    protected = verify_protected_baselines(ROOT, reviews)
    reports = build_stage9_2_1_reports(
        ROOT,
        reviews,
        base,
        updated,
        validation=validation,
        protected_baselines=protected,
    )

    assert protected["ok"] is True
    assert reports["stage9_2_1_acceptance"]["ok"] is True
    assert reports["stage9_2_1_acceptance"]["status"] == "verified"
    assert reports["stage9_2_1_acceptance"]["release_ready"] is False
    assert reports["stage9_2_1_acceptance"]["next_phase_started"] is False
    assert reports["stage9_2_1_acceptance"]["downloads_performed"] is False
    assert reports["stage9_2_1_acceptance"]["holdout_modified"] is False
    assert reports["stage9_2_1_acceptance"]["stage8_boundary"]["release_ready"] is False
    assert reports["stage9_2_1_acceptance"]["summary"][
        "ready_for_explicit_user_approval"
    ] == ["starrydata2"]
    assert reports["stage9_2_1_acceptance"]["summary"][
        "awaiting_prerequisites"
    ] == ["materials_project", "jarvis"]

    plan = reports["next_small_batch_download_plan"]
    assert plan["execution_authorized"] is False
    assert plan["downloads_performed"] is False
    candidates = plan["sources"]["starrydata2"]["download_files"]
    assert len(candidates) == 3
    assert {item["asset"] for item in candidates} == {
        "BatteryMaterials_curves.csv.gz",
        "BatteryMaterials_papers.csv.gz",
        "BatteryMaterials_samples.csv.gz",
    }
    assert all(
        item["contains_images"] is False
        and len(item["sha256"]) == 64
        and item["bytes"] > 0
        for item in candidates
    )
    assert plan["sources"]["jarvis"]["status"] == (
        "blocked_no_verified_small_batch_route"
    )

    matrix = reports["data_usage_permission_matrix"]
    assert matrix["summary"]["row_count"] == 12
    assert matrix["summary"]["reviewed_count"] == 5
    assert matrix["summary"]["pending_review_count"] == 7
    assert all(
        row["asset_component"]
        and row["download_allowed"]
        and row["training_allowed"]
        and row["image_rights"]
        for row in matrix["rows"]
    )

    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        output_dir = tmp / "reports"
        registry_file = tmp / "external_dataset_registry.json"
        written = write_stage9_2_1_reports(
            reports,
            output_dir,
            project_root=ROOT,
            registry_path=registry_file,
            reviews_path=REVIEWS_PATH,
        )
        assert len(written) == 10
        assert registry_file.is_file()
        assert (output_dir / "source_license_review_report.json").is_file()
        assert (output_dir / "download_conditions_comparison.json").is_file()
        assert (output_dir / "registry_update_record.json").is_file()
        assert (output_dir / "data_usage_permission_matrix.json").is_file()
        assert (output_dir / "next_small_batch_download_plan.json").is_file()
        assert (output_dir / "stage9_2_1_acceptance.json").is_file()
        assert (output_dir / "stage9_2_1_external_dataset_registry.json").is_file()
        assert (output_dir / "stage9_2_1_implementation_report.md").is_file()
        assert (output_dir / "artifact_checksums.json").is_file()
        checksum = json.loads(
            (output_dir / "artifact_checksums.json").read_text(encoding="utf-8")
        )
        assert checksum["schema_version"] == (
            "mat-ai/stage9.2.1-artifact-checksums/v1"
        )
        assert checksum["input_review_evidence"][0]["sha256"]


def test_actual_phase_acceptance_is_verified_and_stage8_stays_open() -> None:
    reviews = _reviews()
    validation = validate_external_source_reviews(reviews)
    protected = verify_protected_baselines(ROOT, reviews)
    base = read_json(REGISTRY_PATH)
    updated = merge_external_source_reviews_into_registry(
        base,
        reviews,
        validation=validation,
    )
    reports = build_stage9_2_1_reports(
        ROOT,
        reviews,
        base,
        updated,
        validation=validation,
        protected_baselines=protected,
    )
    acceptance = reports["stage9_2_1_acceptance"]

    assert acceptance["ok"] is True
    assert acceptance["status"] == "verified"
    assert acceptance["user_review_required"] is True
    assert acceptance["next_phase_started"] is False
    assert acceptance["release_ready"] is False
    assert acceptance["release_manifest"] is False
    assert all(acceptance["checks"].values())
    assert base["record_count"] == 17
    assert updated["record_count"] == 17
