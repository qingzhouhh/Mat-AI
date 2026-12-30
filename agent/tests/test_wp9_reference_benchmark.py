from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import shutil

import pytest

from matcurvs_patch.data_governance.contracts import read_json, read_jsonl, sha256_file
from matcurvs_patch.model_optimization.reference_benchmarks import (
    BENCHMARK_ID,
    REFERENCE_EXTERNAL_MIN_RECORDS,
    REFERENCE_SYNTHETIC_MIN_SAMPLES,
    REFERENCE_SYNTHETIC_MIN_SCENARIOS,
    assess_g7_readiness,
    build_reference_benchmark,
    evaluate_external_benchmark,
    evaluate_synthetic_benchmark,
    load_external_reference_records,
    load_synthetic_samples,
    validate_frozen_benchmark,
)
from matcurvs_patch.model_optimization.reference_consistency_v2 import (
    CONSISTENCY_EVALUATION_SCHEMA_V2,
    REAL_WORLD_SAMPLE_SCHEMA_V2,
    evaluate_consistency_reports_v2,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def benchmark(tmp_path_factory: pytest.TempPathFactory) -> Path:
    destination = tmp_path_factory.mktemp("wp9_reference") / "benchmark"
    result = build_reference_benchmark(
        project_root=PROJECT_ROOT,
        benchmark_root=destination,
        overwrite=True,
    )
    assert result["ok"] is True
    return destination


def _all_keys(value: object) -> set[str]:
    keys: set[str] = set()
    if isinstance(value, dict):
        for key, item in value.items():
            keys.add(str(key))
            keys.update(_all_keys(item))
    elif isinstance(value, list):
        for item in value:
            keys.update(_all_keys(item))
    return keys


def test_synthetic_dataset_is_reproducible_and_covers_required_scope(
    benchmark: Path,
    tmp_path: Path,
) -> None:
    second = tmp_path / "second_benchmark"
    result = build_reference_benchmark(
        project_root=PROJECT_ROOT,
        benchmark_root=second,
        overwrite=True,
    )
    assert result["ok"] is True

    first_files = {
        path.relative_to(benchmark / "synthetic").as_posix(): sha256_file(path)
        for path in sorted((benchmark / "synthetic").rglob("*"))
        if path.is_file()
    }
    second_files = {
        path.relative_to(second / "synthetic").as_posix(): sha256_file(path)
        for path in sorted((second / "synthetic").rglob("*"))
        if path.is_file()
    }
    assert first_files == second_files
    assert len(first_files) > 300

    manifest = read_json(benchmark / "synthetic" / "manifest.json")
    assert manifest["sample_count"] >= REFERENCE_SYNTHETIC_MIN_SAMPLES
    assert manifest["scenario_count"] >= REFERENCE_SYNTHETIC_MIN_SCENARIOS
    assert set(manifest["split_counts"]) == {"train", "validation", "test"}
    assert {
        "single_curve_linear",
        "multi_curve_linear",
        "same_color_crossing",
        "close_parallel_curves",
        "semi_transparent_overlap",
        "long_occlusion",
        "short_breaks",
        "dashed_multicolor",
        "dotted_log_axis",
        "dense_legend",
        "dark_background_thick_lines",
        "low_resolution",
        "multi_panel",
        "noisy_crowded",
        "anomalous_chart",
    }.issubset(manifest["scenario_counts"])


def test_synthetic_truth_masks_centerlines_coordinates_and_split_isolation(
    benchmark: Path,
) -> None:
    samples = load_synthetic_samples(benchmark)
    assert len(samples) >= REFERENCE_SYNTHETIC_MIN_SAMPLES
    seen_ids: set[str] = set()
    scenario_to_splits: dict[str, set[str]] = {}
    family_to_splits: dict[str, set[str]] = {}
    parameter_to_splits: dict[str, set[str]] = {}
    for sample in samples:
        sample_id = str(sample["sample_id"])
        assert sample_id not in seen_ids
        seen_ids.add(sample_id)
        assert sample["historical_holdout_reused"] is False
        assert sample["label_origin"] == "generator_truth"
        assert sample["curve_count"] == len(sample["instance_masks"])
        assert sample["curve_count"] == len(sample["centerlines"])
        assert sample["curve_count"] == len(sample["xy_pixel_coordinates"])
        image_path = benchmark / sample["image_path"]
        assert image_path.is_file()
        assert sha256_file(image_path) == sample["image_hash"]
        for mask in sample["instance_masks"]:
            mask_path = benchmark / mask["path"]
            assert mask_path.is_file()
            assert sha256_file(mask_path) == mask["sha256"]
            assert mask["pixel_count"] is not None and mask["pixel_count"] > 0
        for centerline in sample["centerlines"]:
            center_path = benchmark / centerline["path"]
            assert center_path.is_file()
            assert sha256_file(center_path) == centerline["sha256"]
            assert centerline["pixel_count"] is not None and centerline["pixel_count"] > 0
        assert sample["axis_calibration_ground_truth"]
        assert all(
            "x_ticks" in axis and "y_ticks" in axis
            for axis in sample["axis_calibration_ground_truth"]
        )
        scenario_to_splits.setdefault(sample["scenario"], set()).add(sample["split"])
        family_to_splits.setdefault(sample["scenario_family"], set()).add(sample["split"])
        parameter_to_splits.setdefault(sample["parameter_family"], set()).add(sample["split"])
    assert all(len(value) == 1 for value in scenario_to_splits.values())
    assert all(len(value) == 1 for value in family_to_splits.values())
    assert all(len(value) == 1 for value in parameter_to_splits.values())


def test_external_reference_fails_closed_and_never_claims_pixel_truth(
    benchmark: Path,
) -> None:
    source_manifest = read_json(benchmark / "external" / "source_manifest.json")
    sources = {item["dataset_id"]: item for item in source_manifest["sources"]}
    assert sources["materials_project"]["license_status"] == "pending_review"
    assert sources["materials_project"]["admission_status"] == "blocked_license"
    assert sources["materials_project"]["reference_records"] == []
    assert sources["starrydata2"]["admission_status"] == "admitted_numeric_reference"
    assert sources["jarvis"]["admission_status"] == "admitted_numeric_reference"

    records = load_external_reference_records(benchmark)
    assert len(records) >= REFERENCE_EXTERNAL_MIN_RECORDS
    assert not any(record["dataset_id"] == "materials_project" for record in records)
    for record in records:
        assert record["historical_holdout_reused"] is False
        assert record["pixel_truth_allowed"] is False
        assert record["image_mask_truth_allowed"] is False
        assert record["legend_binding_truth_allowed"] is False
        assert record["raw_source_copy"] is False
        assert "mask_path" not in record
        assert "pixel_points" not in record
    jarvis = [item for item in records if item["dataset_id"] == "jarvis"]
    assert jarvis
    assert all("ehull" not in item["values"] for item in jarvis)
    starry = [item for item in records if item["dataset_id"] == "starrydata2"]
    assert starry
    assert all("x_values" in item and "y_values" in item for item in starry)


def test_real_world_stays_unmaterialized_without_per_image_rights(
    benchmark: Path,
) -> None:
    manifest = read_json(benchmark / "real_world" / "manifest.json")
    assert manifest["status"] == "blocked_not_materialized"
    assert manifest["materialized"] is False
    assert manifest["sample_count"] == 0
    assert manifest["explicit_image_rights_count"] == 0
    assert manifest["historical_holdout_reused"] is False
    assert not list((benchmark / "real_world").rglob("*.png"))
    assert not list((benchmark / "real_world").rglob("*.jpg"))


def test_metrics_separate_missing_abstain_wrong_and_proxy_claim_ceilings(
    benchmark: Path,
) -> None:
    samples = load_synthetic_samples(benchmark)
    perfect = next(
        sample for sample in samples
        if sample["split"] == "train" and sample["legend_to_curve_mapping"]
    )
    wrong = next(
        sample for sample in samples
        if sample["sample_id"] != perfect["sample_id"] and sample["scenario_family"] != "overlap_crossing"
    )
    abstained = next(
        sample for sample in samples
        if sample["sample_id"] not in {perfect["sample_id"], wrong["sample_id"]}
    )
    perfect_prediction = {
        "sample_id": perfect["sample_id"],
        "status": "ok",
        "curve_count": perfect["curve_count"],
        "panels": [item["box"] for item in perfect["axis_calibration_ground_truth"]],
        "curve_masks": [
            {"curve_id": item["curve_id"], "path": item["path"]}
            for item in perfect["instance_masks"]
        ],
        "numeric_curves": [
            {"curve_id": item["curve_id"], "real_points": item["real_points"]}
            for item in perfect["xy_pixel_coordinates"]
        ],
        "legend_bindings": [
            {"curve_id": item["curve_id"], "label": item["label"]}
            for item in perfect["legend_to_curve_mapping"]
        ],
    }
    wrong_prediction = {
        "sample_id": wrong["sample_id"],
        "status": "ok",
        "curve_count": int(wrong["curve_count"]) + 1,
    }
    abstain_prediction = {
        "sample_id": abstained["sample_id"],
        "status": "abstain",
        "curve_count": None,
    }
    result = evaluate_synthetic_benchmark(
        benchmark,
        [perfect_prediction, wrong_prediction, abstain_prediction],
    )
    count = result["curve_count"]
    assert count["denominator_total"] == len(samples)
    assert count["answered"] == 2
    assert count["abstained"] == 1
    assert count["missing_predictions"] == len(samples) - 3
    assert count["exact_k_rate"] == pytest.approx(1 / len(samples))
    assert count["answered_exact_k_rate"] == pytest.approx(0.5)
    assert count["missing_prediction_rate"] == pytest.approx((len(samples) - 3) / len(samples))
    assert count["abstention_rate"] == pytest.approx(1 / len(samples))
    assert result["panel_detection"]["precision"] == 1.0
    assert result["panel_detection"]["mean_matched_iou"] == 1.0
    assert result["instance_masks"]["mask_evaluated"] == perfect["curve_count"]
    assert result["instance_masks"]["mean_matched_iou"] == pytest.approx(1.0)
    assert result["numeric_recovery"]["evaluated_points"] > 0
    assert result["numeric_recovery"]["pointwise_mae"] == pytest.approx(0.0)
    assert result["legend_binding"]["binding_accuracy"] is not None
    assert result["claim_ceiling"] == "accuracy_within_generated_domain"
    assert "human_gold_accuracy" not in _all_keys(result)

    empty = evaluate_synthetic_benchmark(benchmark, None)
    assert empty["curve_count"]["exact_k_rate"] is None
    assert empty["curve_count"]["mean_abs_error"] is None
    assert empty["curve_count"]["missing_prediction_rate"] == 1.0
    assert empty["legend_binding"]["binding_accuracy"] is None
    assert empty["numeric_recovery"]["pointwise_mae"] is None


def test_external_agreement_metrics_do_not_become_accuracy(benchmark: Path) -> None:
    records = load_external_reference_records(benchmark)
    starry = next(item for item in records if item["dataset_id"] == "starrydata2")
    jarvis = next(item for item in records if item["dataset_id"] == "jarvis")
    predictions = [
        {
            "reference_id": starry["reference_id"],
            "status": "ok",
            "predicted_x": starry["x_values"],
            "predicted_y": starry["y_values"],
        },
        {
            "reference_id": jarvis["reference_id"],
            "status": "ok",
            "values": jarvis["values"],
        },
    ]
    result = evaluate_external_benchmark(benchmark, predictions)
    assert result["claim_ceiling"] == "agreement_only"
    assert result["accuracy_claim_allowed"] is False
    assert result["starrydata2_numeric_agreement"]["pointwise_mae"] == pytest.approx(0.0)
    assert 0.0 < result["starrydata2_numeric_agreement"]["missing_reference_rate"] < 1.0
    for field in ("formation_energy_peratom", "optb88vdw_bandgap", "density"):
        assert result["jarvis_property_agreement"]["fields"][field]["mae"] == pytest.approx(0.0)
    assert "human_gold_accuracy" not in _all_keys(result)

    empty = evaluate_external_benchmark(benchmark, None)
    assert empty["starrydata2_numeric_agreement"]["missing_reference_rate"] == 1.0
    assert empty["starrydata2_numeric_agreement"]["pointwise_mae"] is None
    assert empty["jarvis_property_agreement"]["evaluated_records"] == 0
    assert all(
        details["mae"] is None
        for details in empty["jarvis_property_agreement"]["fields"].values()
    )


def test_consistency_requires_rights_and_never_reports_accuracy() -> None:
    rejected = evaluate_consistency_reports_v2([
        {
            "schema_version": REAL_WORLD_SAMPLE_SCHEMA_V2,
            "sample_id": "no-rights",
            "source_kind": "paper_figure",
            "explicit_image_rights": False,
            "rights_evidence_id": "rights-001",
            "source_pdf_or_url": "papers/fixture.pdf",
            "image_sha256": "a" * 64,
            "claim_ceiling": "consistency_only",
            "consistency_checks": {"curve_continuity": True},
            "historical_holdout_reused": False,
        }
    ])
    assert rejected["rejected_records"] == ["records[0]:explicit_image_rights_not_true"]
    assert rejected["accepted_records"] == 0
    assert rejected["checks"] == {}

    accepted = evaluate_consistency_reports_v2([
        {
            "schema_version": REAL_WORLD_SAMPLE_SCHEMA_V2,
            "sample_id": "rights-ok",
            "source_kind": "paper_figure",
            "explicit_image_rights": True,
            "rights_evidence_id": "rights-002",
            "source_pdf_or_url": "papers/fixture.pdf",
            "image_sha256": "b" * 64,
            "claim_ceiling": "consistency_only",
            "consistency_checks": {
                "curve_continuity": True,
                "axis_monotonicity": False,
                "evidence_citation_completeness": None,
            },
            "historical_holdout_reused": False,
        }
    ])
    assert accepted["accepted_records"] == 1
    assert accepted["accepted_record_ids"] == ["rights-ok"]
    assert accepted["rejected_record_count"] == 0
    assert accepted["schema_version"] == CONSISTENCY_EVALUATION_SCHEMA_V2
    assert accepted["checks"]["curve_continuity"]["pass_rate"] == 1.0
    assert accepted["checks"]["axis_monotonicity"]["pass_rate"] == 0.0
    assert accepted["checks"]["evidence_citation_completeness"]["denominator_evaluated"] == 0
    assert accepted["checks"]["evidence_citation_completeness"]["pass_rate"] is None
    assert accepted["accuracy_reported"] is False
    assert "accuracy" not in _all_keys(accepted)


def test_consistency_fails_closed_for_agreement_and_invalid_records() -> None:
    base = {
        "schema_version": REAL_WORLD_SAMPLE_SCHEMA_V2,
        "sample_id": "agreement-without-reference",
        "source_kind": "paper_figure",
        "explicit_image_rights": True,
        "rights_evidence_id": "rights-003",
        "source_pdf_or_url": "papers/fixture.pdf",
        "image_sha256": "c" * 64,
        "claim_ceiling": "agreement",
        "consistency_checks": {"curve_continuity": True},
        "historical_holdout_reused": False,
    }
    result = evaluate_consistency_reports_v2([
        base,
        {**base, "sample_id": "unsupported-check", "claim_ceiling": "consistency_only", "consistency_checks": {"unknown_check": True}},
        {**base, "sample_id": "bad-hash", "claim_ceiling": "consistency_only", "image_sha256": "not-a-sha"},
    ])
    assert result["accepted_records"] == 0
    assert any("agreement_requires_independent_numeric_reference" in item for item in result["rejected_records"])
    assert any("unsupported_check:unknown_check" in item for item in result["rejected_records"])
    assert any("image_sha256_invalid" in item for item in result["rejected_records"])

    valid_agreement = evaluate_consistency_reports_v2([
        {
            **base,
            "independent_numeric_reference_id": "ref-001",
        }
    ])
    assert valid_agreement["accepted_records"] == 1
    assert valid_agreement["accuracy_reported"] is False


def test_freeze_detects_tampering_and_preserves_human_gold_and_holdout_rules(
    benchmark: Path,
    tmp_path: Path,
) -> None:
    validation = validate_frozen_benchmark(benchmark, project_root=PROJECT_ROOT)
    assert validation["ok"] is True
    assert validation["historical_holdout_reused"] is False

    copy = tmp_path / "tampered"
    shutil.copytree(benchmark, copy)
    sample_file = next((copy / "synthetic" / "samples").rglob("*.json"))
    payload = json.loads(sample_file.read_text(encoding="utf-8"))
    payload["curve_count"] = int(payload["curve_count"]) + 1
    sample_file.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")
    tampered = validate_frozen_benchmark(copy, project_root=PROJECT_ROOT)
    assert tampered["ok"] is False
    assert any("hash_mismatch:" in item for item in tampered["errors"])

    manifest = read_json(benchmark / "manifest.json")
    split = read_json(benchmark / "split_manifest.json")
    source_license = read_json(benchmark / "source_and_license.json")
    assert manifest["benchmark_id"] == BENCHMARK_ID
    assert manifest["human_gold_preserved"] is True
    assert manifest["historical_round2_holdout_reused"] is False
    assert split["historical_round2_holdout"] == {"allowed": False, "reused": False}
    refs = {item["path"]: item for item in source_license["human_gold_contract_refs"]}
    for relative in (
        "configs/scientific_validation/annotation_protocol.v1.json",
        "configs/scientific_validation/gold_dataset.v1.json",
        "configs/scientific_validation/independent_reference_benchmark.v1.json",
    ):
        assert relative in refs
        assert refs[relative]["exists"] is True
        assert refs[relative]["sha256"] == sha256_file(PROJECT_ROOT / relative)

    g7 = assess_g7_readiness(benchmark, project_root=PROJECT_ROOT)
    assert g7["g7_ready"] is False
    assert g7["automatic_g7_pass"] is False
    assert g7["scientifically_verified"] is False
    assert g7["layers"]["synthetic_ground_truth"]["ready_for_scoped_benchmark"] is True
    assert g7["layers"]["real_world_consistency"]["ready_for_materialization"] is False

