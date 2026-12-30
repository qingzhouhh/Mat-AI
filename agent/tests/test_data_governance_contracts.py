from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from matcurvs_patch.data_governance.annotations import normalize_annotation
from matcurvs_patch.data_governance.contracts import (
    ANNOTATION_SCHEMA,
    DUPLICATE_REPORT_SCHEMA,
    missing_required_fields,
)
from matcurvs_patch.data_governance.images import (
    detect_duplicate_groups,
    hamming_distance_hex,
    inspect_image,
)
from matcurvs_patch.data_governance.licenses import get_license_record


def test_matcurvs_l1_annotation_normalizes_to_one_schema() -> None:
    annotation = {
        "lines": {
            "Line_1": {
                "points": [
                    {"pixel": [x, 30 + x % 7], "real": [x * 0.1, 2.0]}
                    for x in range(10, 110)
                ]
            }
        },
        "axis_detection": {
            "x_axis_line": [0, 100, 120, 100],
            "y_axis_line": [0, 0, 0, 100],
            "x_ticks": [[0.0, [0.0, 100.0]]],
            "y_ticks": [[1.0, [0.0, 0.0]]],
            "mapping_ready": True,
        },
    }

    normalized = normalize_annotation(annotation, image_size=(120, 100))

    assert normalized["schema_version"] == ANNOTATION_SCHEMA
    assert normalized["source_format"] == "matcurvs_l1"
    assert normalized["annotation_version"] == "matcurvs_l1-lines-v1"
    assert normalized["curve_count"] == 1
    assert normalized["viable_curve_count"] == 1
    assert normalized["curves"][0]["label"] == "Line_1"
    assert normalized["curves"][0]["point_count"] == 100
    assert normalized["curves"][0]["usable"] is True
    assert set(normalized["task_labels"]) >= {
        "instance",
        "foreground",
        "trajectory",
        "calibration",
    }


def test_annotation_validation_flags_outside_and_jump_without_changing_data() -> None:
    annotation = {
        "curves": [{
            "curve_id": "C1",
            "pixel_points": [[0, 0], [100, 10], [400, 300]],
        }],
        "axis": {"plot_boxes": [[0, 0, 100, 100]]},
    }

    normalized = normalize_annotation(annotation, image_size=(100, 100))

    curve = normalized["curves"][0]
    assert curve["outside_image_points"] == 2
    assert curve["large_jump_count"] >= 1
    assert "points_outside_image" in curve["issues"]
    assert "large_point_jump_review" in curve["issues"]
    assert curve["usable"] is False
    assert normalized["usable"] is False


def test_image_inspection_detects_unreadable_blank_and_low_resolution(
    tmp_path: Path,
) -> None:
    unreadable = tmp_path / "broken.png"
    unreadable.write_bytes(b"not an image")
    assert inspect_image(unreadable).readable is False
    assert inspect_image(unreadable).quality_level == "C"

    blank = np.full((120, 160, 3), 255, dtype=np.uint8)
    blank_path = tmp_path / "blank.png"
    cv2.imwrite(str(blank_path), blank)
    blank_result = inspect_image(blank_path)
    assert blank_result.quality_level == "C"
    assert "blank_or_near_blank" in blank_result.issues

    tiny = np.full((40, 40, 3), 255, dtype=np.uint8)
    tiny_path = tmp_path / "tiny.png"
    cv2.imwrite(str(tiny_path), tiny)
    tiny_result = inspect_image(tiny_path)
    assert tiny_result.quality_level == "C"
    assert "resolution_too_low" in tiny_result.issues


def test_duplicate_detector_reports_exact_and_near_groups_without_deletion() -> None:
    rows = [
        {
            "sample_id": "sample_a",
            "image_sha256": "a" * 64,
            "perceptual_hash": "0000000000000000",
        },
        {
            "sample_id": "sample_b",
            "image_sha256": "a" * 64,
            "perceptual_hash": "0000000000000000",
        },
        {
            "sample_id": "sample_c",
            "image_sha256": "b" * 64,
            "perceptual_hash": "0000000000000001",
        },
        {
            "sample_id": "sample_e",
            "image_sha256": "d" * 64,
            # Six bits differ and no aligned 16-bit band matches. Eight-byte
            # candidate bands still find the pair at the default threshold.
            "perceptual_hash": "0100010101000101",
        },
        {
            "sample_id": "sample_d",
            "image_sha256": "c" * 64,
            "perceptual_hash": "ffffffffffffffff",
        },
    ]

    report = detect_duplicate_groups(rows, max_hamming=6)

    assert report["schema_version"] == DUPLICATE_REPORT_SCHEMA
    assert report["policy"]["automatic_deletion"] is False
    assert report["exact_groups"][0]["sample_ids"] == ["sample_a", "sample_b"]
    assert any(
        group["sample_ids"]
        == ["sample_a", "sample_b", "sample_c", "sample_e"]
        for group in report["near_groups"]
    )
    assert report["near_pairs"]
    assert all(pair["right"] != "sample_d" for pair in report["near_pairs"])
    assert hamming_distance_hex("0000000000000000", "0000000000000001") == 1


def test_license_registry_is_queryable_and_unknown_sources_are_conservative() -> None:
    known = get_license_record("matcurvs_l1")
    synthetic = get_license_record("project_synthetic")
    unknown = get_license_record("not-registered")

    assert known["license_status"] == "access_controlled"
    assert known["redistribution"] == "review_required"
    assert synthetic["redistribution"] == "allowed_with_project_notice"
    assert unknown["license_status"] == "unknown"
    assert unknown["redistribution"] == "verification_required"


def test_required_sample_fields_are_reported_without_mutation() -> None:
    record = {"sample_id": "sample_1"}
    original = dict(record)

    missing = missing_required_fields(record)

    assert "image_sha256" in missing
    assert "split" in missing
    assert record == original
