from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent.contracts import sha256_file
from agent.review_revision import (
    ReviewRevisionError,
    materialize_review_corrections,
    validate_corrections,
)


def _parent_document() -> dict:
    return {
        "status": "degraded",
        "coordinate_space": "pixel",
        "curve_count": 3,
        "n_curves": 3,
        "curves": [
            {
                "label": "curve_1",
                "coordinate_space": "pixel",
                "pixel_points": [[0.0, 100.0], [50.0, 80.0], [100.0, 60.0]],
                "stats": {"x_min": 0.0, "x_max": 100.0},
            },
            {
                "label": "curve_2",
                "coordinate_space": "pixel",
                "pixel_points": [[0.0, 120.0], [50.0, 95.0], [100.0, 70.0]],
                "stats": {"x_min": 0.0, "x_max": 100.0},
            },
            {
                "label": "curve_3",
                "coordinate_space": "pixel",
                "pixel_points": [[0.0, 140.0], [50.0, 110.0], [100.0, 80.0]],
                "stats": {"x_min": 0.0, "x_max": 100.0},
            },
        ],
        "calibration": {"coordinate_space": "pixel"},
        "semantic_context": {
            "technique": "Generic",
            "series_labels": ["curve_1", "curve_2", "curve_3"],
            "series_bindings": [],
        },
        "peak_analysis": [],
    }


def _review(parent: Path) -> dict:
    return {
        "review_id": "rev_revision_unit",
        "result_file": str(parent),
        "user_id": "researcher",
    }


def test_review_revision_applies_all_corrections_without_mutating_parent(
    tmp_path: Path,
) -> None:
    project = tmp_path / "project"
    parent = project / "data" / "uploads" / "parent.json"
    parent.parent.mkdir(parents=True)
    parent.write_text(json.dumps(_parent_document(), ensure_ascii=False), encoding="utf-8")
    parent_sha_before = sha256_file(parent)
    parent_bytes_before = parent.read_bytes()

    corrections = {
        "axis_mapping": {
            "kind": "linear",
            "source": "pixel",
            "x_ticks": [
                {"pixel": 0.0, "value": 10.0},
                {"pixel": 100.0, "value": 20.0},
            ],
        },
        "legend_bindings": [
            {"curve_index": 1, "label": "phase-A"},
            {"curve_index": 3, "label": "phase-B"},
        ],
        "enabled_curves": [1, 3],
        "peaks": [
            {
                "curve_index": 3,
                "peaks": [
                    {
                        "peak_position": 31.7,
                        "relative_intensity": 100.0,
                        "detection_confidence": 1.0,
                    }
                ],
            }
        ],
        "family": "XRD",
        "material_context": {"formula": "NaCl", "source": "human_review"},
        "notes": "confirmed axes and phase peaks",
    }
    revision = materialize_review_corrections(
        _review(parent),
        corrections,
        reviewer="reviewer-a",
        root=project,
    )

    assert parent.read_bytes() == parent_bytes_before
    assert sha256_file(parent) == parent_sha_before
    assert revision["parent_sha256"] == parent_sha_before
    assert revision["parent_unchanged"] is True
    assert revision["corrected_file"].startswith(str(project / "data" / "reviews" / "corrected"))
    assert revision["artifact_id"]
    assert Path(revision["corrected_file"]).is_file()
    assert Path(revision["training_record"]).is_file()

    corrected = json.loads(Path(revision["corrected_file"]).read_text(encoding="utf-8"))
    assert corrected["review_revision"]["revision_id"] == revision["revision_id"]
    assert corrected["coordinate_space"] == "x_real_y_pixel"
    assert corrected["calibration"]["coordinate_space"] == "x_real_y_pixel"
    assert corrected["calibration"]["x_axis_calibrated"] is True
    assert corrected["calibration"]["x"]["coefficients"] == pytest.approx([0.1, 10.0])
    assert corrected["curve_count"] == 2
    assert corrected["n_curves"] == 2
    assert [item["label"] for item in corrected["curves"]] == ["phase-A", "phase-B"]
    assert [item["coordinate_space"] for item in corrected["curves"]] == [
        "x_real_y_pixel",
        "x_real_y_pixel",
    ]
    assert corrected["curves"][0]["x_real_y_pixel_points"][0] == pytest.approx([10.0, 100.0])
    assert corrected["curves"][1]["x_real_y_pixel_points"][-1] == pytest.approx([20.0, 80.0])
    assert corrected["curves"][0]["stats"]["x_min"] == pytest.approx(10.0)
    assert corrected["curves"][1]["stats"]["x_max"] == pytest.approx(20.0)
    assert corrected["semantic_context"]["technique"] == "XRD"
    assert corrected["semantic_context"]["series_labels"] == ["phase-A", "phase-B"]
    assert corrected["material_context"]["formula"] == "NaCl"
    assert corrected["peak_analysis"][0]["curve_index"] == 2
    assert corrected["peak_analysis"][0]["series"] == "phase-B"
    assert corrected["peak_analysis"][0]["peaks"][0]["peak_position"] == pytest.approx(31.7)

    training = json.loads(Path(revision["training_record"]).read_text(encoding="utf-8"))
    assert training["source_type"] == "human_review"
    assert training["split"] == "human_reviewed"
    assert training["use_for_training"] is True
    assert training["parent_sha256"] == parent_sha_before
    assert training["corrected_sha256"] == revision["corrected_sha256"]
    assert training["corrected_artifact_id"] == revision["artifact_id"]

    manifest = Path(revision["training_manifest"])
    lines = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line]
    assert len(lines) == 1
    assert lines[0]["revision_id"] == revision["revision_id"]

    artifact_dir = project / "data" / "artifacts"
    assert list(artifact_dir.glob("*/*.json"))

    duplicate = materialize_review_corrections(
        _review(parent),
        corrections,
        reviewer="reviewer-a",
        root=project,
    )
    assert duplicate["revision_id"] == revision["revision_id"]
    assert manifest.read_text(encoding="utf-8").count("\n") == 1


def test_review_revision_rejects_invalid_schema_index_and_parent_escape(
    tmp_path: Path,
) -> None:
    with pytest.raises(ReviewRevisionError) as empty:
        validate_corrections({})
    assert empty.value.code == "empty_corrections"

    with pytest.raises(ReviewRevisionError) as unknown:
        validate_corrections({"unknown_field": 1})
    assert unknown.value.code == "unsupported_correction_field"

    project = tmp_path / "project"
    parent = project / "data" / "parent.json"
    parent.parent.mkdir(parents=True)
    parent.write_text(json.dumps(_parent_document()), encoding="utf-8")

    with pytest.raises(ReviewRevisionError) as bad_index:
        materialize_review_corrections(
            _review(parent),
            {"legend_bindings": [{"curve_index": 99, "label": "phase-X"}]},
            reviewer="reviewer-a",
            root=project,
        )
    assert bad_index.value.code == "curve_index_out_of_range"
    assert not (project / "data" / "reviews" / "corrected").exists()

    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps(_parent_document()), encoding="utf-8")
    with pytest.raises(ReviewRevisionError) as escaped:
        materialize_review_corrections(
            _review(outside),
            {"family": "XRD"},
            reviewer="reviewer-a",
            root=project,
        )
    assert escaped.value.code == "review_result_path_invalid"


def test_log_axis_correction_uses_log10_fit() -> None:
    normalized = validate_corrections({
        "axis_mapping": {
            "kind": "log10",
            "source": "pixel",
            "x_ticks": [
                {"pixel": 0.0, "value": 1.0},
                {"pixel": 100.0, "value": 10.0},
            ],
        }
    })
    assert normalized["axis_mapping"]["fit_from_x_ticks"] == 2
    assert normalized["axis_mapping"]["slope"] == pytest.approx(0.01)
    assert normalized["axis_mapping"]["intercept"] == pytest.approx(0.0)
