from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

import matcurvs_patch.runtime.stage20_wp6_6_4_data_governance as governance


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows
        ),
        encoding="utf-8",
    )


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _minimal_l1_fixture(root: Path) -> Path:
    dataset_root = root / governance.MATCURVS_L1_REL
    dataset_root.mkdir(parents=True)
    image_paths: list[Path] = []
    annotation_paths: list[Path] = []
    sample_rows: list[dict[str, object]] = []

    for index, split in ((1, "train"), (2, "holdout")):
        image = dataset_root / f"image_{index}.png"
        annotation = dataset_root / f"annotation_{index}.json"
        normalized = dataset_root / "processed" / "annotations" / f"sample_{index}.json"
        image.write_bytes(f"image-{index}".encode())
        annotation.write_text(json.dumps({"curves": index}), encoding="utf-8")
        normalized.parent.mkdir(parents=True, exist_ok=True)
        normalized.write_text(json.dumps({"normalized": index}), encoding="utf-8")
        image_paths.append(image)
        annotation_paths.append(annotation)
        sample_rows.append(
            {
                "sample_id": f"sample-{index}",
                "paper_id": f"paper-{index}",
                "split": split,
                "image_path": str(image),
                "image_sha256": _sha(image),
                "annotation_path": str(annotation),
                "annotation_sha256": _sha(annotation),
                "normalized_annotation_path": normalized.relative_to(dataset_root).as_posix(),
                "normalized_annotation_sha256": _sha(normalized),
                "license_status": "access_controlled",
                "redistribution_status": "review_required",
                "label_origin": "human_manual",
            }
        )

    label_rows = [
        {
            "sample_id": f"sample-{index}",
            "label_origin": "human_manual",
            "license_status": "access_controlled",
        }
        for index in (1, 2)
    ]
    splits = {
        "sample_ids_by_split": {"train": ["sample-1"], "holdout": ["sample-2"]},
        "group_ids_by_split": {"train": ["paper-1"], "holdout": ["paper-2"]},
        "sample_counts": {"train": 1, "holdout": 1},
        "group_counts": {"train": 1, "holdout": 1},
        "curve_counts_by_split": {"train": 1, "holdout": 1},
        "group_key": "paper_id",
    }
    duplicates = {
        "counts": {"exact_groups": 0, "near_groups": 1},
        "exact_groups": [],
        "near_groups": [{"action": "retain_and_review", "sample_ids": ["sample-1"]}],
        "policy": {"exact": "sha256", "near": "dhash64", "automatic_deletion": False},
    }
    holdout = {
        "lock_digest": "h" * 64,
        "locked_group_ids": ["paper-2"],
        "explicit_holdout_ids": ["sample-2"],
        "expanded_holdout_ids": ["sample-2"],
    }
    usage = {
        "schema_version": "mat-ai/dataset-usage-snapshot/v1",
        "excluded_count": 0,
        "exclusion_reason_counts": {},
        "included_sample_counts_by_split": {"train": 1},
        "included_sample_ids_by_split": {"train": ["sample-1"]},
    }
    _write_jsonl(dataset_root / "manifest.jsonl", sample_rows)
    _write_jsonl(dataset_root / "label_manifest.jsonl", label_rows)
    _write_json(dataset_root / "split_manifest.json", splits)
    _write_json(dataset_root / "duplicate_report.json", duplicates)
    _write_json(dataset_root / "holdout_lock.json", holdout)
    _write_json(dataset_root / "usage_foreground_train_val_v1.json", usage)

    files = {
        "samples": "manifest.jsonl",
        "labels": "label_manifest.jsonl",
        "splits": "split_manifest.json",
        "duplicates": "duplicate_report.json",
        "holdout_lock": "holdout_lock.json",
    }
    hashes = {key: _sha(dataset_root / name) for key, name in files.items()}
    dataset_manifest = {
        "dataset_version": "test-v1",
        "source": "matcurvs_l1",
        "source_version": "test",
        "sample_count": 2,
        "curve_count": 2,
        "publication_eligible": False,
        "holdout_locked": True,
        "holdout_lock_digest": "h" * 64,
        "license_sources": ["matcurvs_l1"],
        "manifest_files": files,
        "manifest_sha256": hashes,
        "split_counts": {"train": 1, "holdout": 1},
    }
    report = {
        "counts": {
            "samples": 2,
            "curves": 2,
            "papers": 2,
            "exact_duplicate_groups": 0,
            "near_duplicate_groups": 1,
        },
        "label_origin": {"human_manual": 2},
        "license_status": {"access_controlled": 2},
        "publication_eligible": False,
    }
    _write_json(dataset_root / "dataset_manifest.json", dataset_manifest)
    _write_json(dataset_root / "dataset_report.json", report)
    return dataset_root


def test_verify_raw_catalog_detects_tampering(tmp_path: Path) -> None:
    raw_file = tmp_path / "data/external/raw/materials_project/a.bin"
    raw_file.parent.mkdir(parents=True)
    raw_file.write_bytes(b"raw-material-data")
    catalog = {
        "entries": [
            {
                "project_path": "data/external/raw/materials_project/a.bin",
                "bytes": raw_file.stat().st_size,
                "sha256": _sha(raw_file),
                "classification": "materials_project_raw_audit_only",
                "training_allowed": False,
                "service_allowed": False,
            }
        ]
    }
    verified = governance._verify_raw_catalog(tmp_path, catalog)
    assert verified["ok"] is True
    assert verified["hash_checked_count"] == 1
    assert verified["items"][0]["sha256_match"] is True

    raw_file.write_bytes(b"tampered-material-data")
    tampered = governance._verify_raw_catalog(tmp_path, catalog)
    assert tampered["ok"] is False
    assert tampered["hash_mismatch_count"] == 1


def test_audit_matcurvs_l1_checks_manifest_hashes_and_holdout(tmp_path: Path) -> None:
    dataset_root = _minimal_l1_fixture(tmp_path)
    result = governance._audit_matcurvs_l1(tmp_path, verify_hashes=True)
    assert result["checks_ok"] is True
    assert result["holdout_locked"] is True
    assert result["holdout_digest_matches"] is True
    assert result["label_origin_counts"] == {"human_manual": 2}
    assert result["splits"]["group_overlaps"] == {}
    assert result["recorded_file_checks"]["images"]["hash_mismatch"] == 0
    assert result["matcurvs_l2"]["status"] == "not_built"

    image = dataset_root / "image_1.png"
    image.write_bytes(b"changed-image")
    tampered = governance._audit_matcurvs_l1(tmp_path, verify_hashes=True)
    assert tampered["checks_ok"] is False
    assert tampered["recorded_file_checks"]["images"]["hash_mismatch"] == 1


def test_source_inventory_preserves_pending_rights_and_schema_mappings() -> None:
    def registry_record(source_id: str, *, training: str) -> dict[str, object]:
        return {
            "dataset_id": source_id,
            "dataset_name": source_id,
            "source_url": f"https://example.test/{source_id}",
            "access_method": "documented-api",
            "version": "v1",
            "license": "review-recorded",
            "commercial_use": training,
            "redistribution": training,
            "attribution": "required",
            "download_allowed": "allowed_with_conditions",
            "training_allowed": training,
            "evaluation_allowed": training,
            "image_rights": "pending_review",
            "review_status": "pending_review" if training == "pending_review" else "reviewed",
            "fields": ["id"],
            "review_evidence": [{"evidence_id": "ev-1", "url": "https://example.test/ev"}],
        }

    source_reviews = {
        "sources": [{"dataset_id": source_id} for source_id in governance.REQUIRED_SOURCE_IDS]
    }
    registry = {
        "records": [
            registry_record("materials_project", training="pending_review"),
            registry_record("jarvis", training="allowed_with_conditions"),
            registry_record("starrydata2", training="allowed_with_conditions"),
        ]
    }
    access_matrix = {
        "sources": [
            {
                "dataset_id": source_id,
                "access_levels": {"local_only": {"allowed": True}},
            }
            for source_id in governance.REQUIRED_SOURCE_IDS
        ]
    }
    result = governance._build_source_inventory(
        generated_at="2026-12-29T00:00:00+00:00",
        input_refs=[],
        source_reviews=source_reviews,
        source_catalog={"sources": []},
        registry=registry,
        wp5_rights={"sources": []},
        access_matrix=access_matrix,
        raw_verification={"items": []},
        mp_audit={"summary_snapshot": {"rows": 163211, "identity": {"unique_identities": 163211}}},
        jarvis_audit={"records": {"rows": 75993, "unique_jid": 75993}},
        starry_verification={"row_counts": {"battery_materials": {"curves": 3}}},
        schema_mapping={
            "mappings": {
                "materials_project": [{"field": "material_id", "unit": "identifier"}],
                "jarvis": [{"field": "jid", "unit": "identifier"}, {"field": "ehull", "unit": "pending_review"}],
                "starrydata2": [{"field": "SID", "unit": "identifier"}],
            },
            "unresolved_units": [{"dataset_id": "jarvis", "field": "ehull", "unit": "pending_review"}],
        },
        quality_report={"asset_count": 17, "verified_count": 17, "needs_review_count": 0},
        duplicate_report={"ok": True, "within_file_duplicates": {}, "materials_project_cross_file_overlap": []},
        l1_audit={"dataset_version": "test", "matcurvs_l2": {"exists": False, "status": "not_built"}},
    )
    by_id = {item["source_id"]: item for item in result["sources"]}
    assert len(by_id) == 3
    assert by_id["materials_project"]["training_allowed"] == "pending_review"
    assert by_id["materials_project"]["schema"]["mapped_fields"][0]["field"] == "material_id"
    assert by_id["jarvis"]["schema"]["unresolved_units"][0]["field"] == "ehull"
    assert by_id["jarvis"]["training_allowed"] == "allowed_with_conditions"
    assert result["release_ready"] is False


def test_permission_matrix_and_approval_gate_fail_closed() -> None:
    source_inventory = {
        "sources": [
            {
                "source_id": "jarvis",
                "download_allowed": "allowed_with_conditions",
                "training_allowed": "allowed_with_conditions",
                "evaluation_allowed": "allowed_with_conditions",
                "commercial_use": "allowed_with_conditions",
                "redistribution": "allowed_with_conditions",
                "image_rights": "pending_review",
            }
        ]
    }
    access_matrix = {
        "sources": [
            {
                "dataset_id": "jarvis",
                "access_levels": {
                    "local_only": {"allowed": True},
                    "external_exposure": {"allowed": False, "reason": "not_authorized"},
                },
            }
        ]
    }
    wp5_production = {
        "approval_evidence_contract": {
            "required_fields": ["approved", "approver", "approved_at", "scope", "evidence_id"]
        },
        "approved_production_sources": [],
        "production_decisions": [
            {
                "dataset_id": "jarvis",
                "allowed": False,
                "service_exposure_allowed": True,
                "reason": "service_exposure_not_authorized",
            }
        ],
    }
    l1 = {"matcurvs_l2": {"exists": False, "status": "not_built"}}
    matrix = governance._build_permission_matrix(
        generated_at="now",
        source_inventory=source_inventory,
        access_matrix=access_matrix,
        wp5_production=wp5_production,
        l1_audit=l1,
    )
    assert matrix["summary"]["approved_production_source_count"] == 0
    assert matrix["summary"]["external_exposure_allowed_count"] == 0
    assert matrix["summary"]["all_permissions_fail_closed"] is True

    approvals = governance._build_production_exposure_approvals(
        generated_at="now",
        wp5_production=wp5_production,
        wp5_acceptance={"external_exposure_enabled": False},
        access_matrix={"production_access_state": "blocked"},
    )
    assert approvals["approved_production_source_count"] == 0
    assert approvals["source_decisions"][0]["unsafe_boolean_without_approval"] is True
    assert approvals["release_ready"] is False

    valid = dict(wp5_production)
    valid["approved_production_sources"] = [
        {
            "dataset_id": "jarvis",
            "approved": True,
            "approver": "owner",
            "approved_at": "2026-12-29T00:00:00+00:00",
            "scope": "internal production",
            "evidence_id": "approval-1",
        }
    ]
    accepted = governance._build_production_exposure_approvals(
        generated_at="now",
        wp5_production=valid,
        wp5_acceptance={"external_exposure_enabled": False},
        access_matrix={"production_access_state": "blocked"},
    )
    assert accepted["approved_production_source_count"] == 1
    assert accepted["production_access_any_source_approved"] is True
    assert accepted["external_exposure_allowed"] is False
    assert accepted["release_ready"] is False


def test_human_holdout_plan_is_design_only_and_covers_boundaries() -> None:
    l1 = {
        "dataset_version": "test",
        "counts": {"samples": 2},
        "label_origin_counts": {"human_manual": 2},
        "holdout_locked": True,
        "splits": {"sample_counts": {"holdout": 1}},
        "holdout_scope": {"locked_group_count": 1},
    }
    plan = governance._build_human_holdout_plan(generated_at="now", l1_audit=l1)
    assert plan["status"] == "design_only_not_materialized"
    assert plan["plan_complete"] is True
    assert plan["new_holdout_created"] is False
    assert plan["new_holdout_evaluated"] is False
    assert plan["eligible_to_build_now"] is False
    assert plan["source_and_rights"]["starrydata2_numeric_curves_as_image_ground_truth"] is False
    assert plan["source_and_rights"]["pseudo_labels_as_human_ground_truth"] is False
    assert plan["annotation_protocol"]["minimum_independent_annotators"] == 2
    assert plan["split_protocol"]["group_key"] == "paper_doi_or_paper_id"
    assert plan["lock_and_access_control"]["two_person_release_required"] is True
    assert plan["release_ready"] is False


def test_scientific_gap_does_not_treat_inference_as_accuracy() -> None:
    result = governance._build_scientific_validation_gap(
        generated_at="now",
        l1_audit={"holdout_locked": True, "counts": {}, "splits": {}, "holdout_scope": {}},
        inference_acceptance={
            "summary": {
                "verified_inference_count": 10,
                "scientific_accuracy_independently_verified_count": 0,
            }
        },
        holdout_plan={"plan_complete": True},
    )
    assert result["independent_human_ground_truth_verified"] is False
    assert result["scientific_accuracy_release_claim_allowed"] is False
    assert result["new_holdout_plan_present"] is True
    assert any(gap["gap_id"] == "model_inference_not_scientific_accuracy" for gap in result["gaps"])


@pytest.mark.parametrize(
    "missing_field",
    ["approved", "approver", "approved_at", "scope", "evidence_id"],
)
def test_approval_requires_every_contract_field(missing_field: str) -> None:
    approval: dict[str, object] = {
        "approved": True,
        "approver": "owner",
        "approved_at": "2026-12-29T00:00:00+00:00",
        "scope": "internal production",
        "evidence_id": "approval-1",
    }
    approval.pop(missing_field)
    required = ["approved", "approver", "approved_at", "scope", "evidence_id"]
    assert governance._approval_object_valid(approval, required) is False
