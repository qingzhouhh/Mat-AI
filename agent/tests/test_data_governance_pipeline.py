from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from matcurvs_patch.data_governance.contracts import (
    REQUIRED_SAMPLE_FIELDS,
    read_json,
    read_jsonl,
)
from matcurvs_patch.data_governance.manifest import (
    MANIFEST_FILENAMES,
    build_governance_dataset,
)
from matcurvs_patch.data_governance.splitting import (
    SplitConfigurationError,
    plan_group_splits,
    validate_group_isolation,
)
from matcurvs_patch.data_governance.validation import validate_governance_dataset


def _write_panel(root: Path, paper: str, panel: int, *, duplicate_image: bool = False) -> str:
    source_id = f"{paper}_{panel}"
    image_dir = root / "images"
    annotation_dir = root / "annotations"
    image_dir.mkdir(parents=True, exist_ok=True)
    annotation_dir.mkdir(parents=True, exist_ok=True)
    image = np.full((140, 220, 3), 255, dtype=np.uint8)
    if not duplicate_image:
        offset = (panel % 3) * 5
        cv2.line(image, (20, 30 + offset), (190, 100 - offset), (30, 80, 190), 2)
    image_path = image_dir / f"{source_id}.png"
    cv2.imwrite(str(image_path), image)
    points = [
        {"pixel": [20 + index * 4, 50 + (index % 5)], "real": [index * 0.1, 1.0]}
        for index in range(40)
    ]
    annotation = {
        "image_path": f"images/{source_id}.png",
        "image_size": [220, 140],
        "axis_range": {"x_min": 0, "x_max": 10, "y_min": 0, "y_max": 1},
        "axis_detection": {
            "x_axis_line": [10, 125, 210, 125],
            "y_axis_line": [10, 10, 10, 125],
            "x_ticks": [[0.0, [10.0, 125.0]], [10.0, [210.0, 125.0]]],
            "y_ticks": [[0.0, [10.0, 125.0]], [1.0, [10.0, 10.0]]],
            "mapping_ready": True,
        },
        "lines": {"Line_1": {"points": points}},
    }
    (annotation_dir / f"{source_id}.json").write_text(
        json.dumps(annotation, indent=2),
        encoding="utf-8",
    )
    return source_id


def _fixture_dataset(tmp_path: Path) -> tuple[Path, Path]:
    source = tmp_path / "raw_l1"
    papers = ("paper_a", "paper_b", "paper_c", "paper_d")
    ids = []
    for paper in papers:
        ids.append(_write_panel(source, paper, 1))
        ids.append(
            _write_panel(
                source,
                paper,
                2,
                duplicate_image=paper in {"paper_b", "paper_d"},
            )
        )
    holdout = source / "leakage_clean_hold.txt"
    # One selected sample from a paper expands to its complete paper group.
    holdout.write_text("paper_a_1\npaper_c_2\n", encoding="utf-8")
    return source, holdout


def test_manifest_build_is_traceable_group_safe_and_deterministic(
    tmp_path: Path,
) -> None:
    source, holdout = _fixture_dataset(tmp_path)
    output = tmp_path / "governance"
    created_at = "2026-12-24T00:00:00+00:00"

    first = build_governance_dataset(
        data_root=source,
        output_dir=output,
        hold_file=holdout,
        seed=7,
        val_fraction=0.5,
        created_at=created_at,
    )
    rows = read_jsonl(output / MANIFEST_FILENAMES["samples"])
    labels = read_jsonl(output / MANIFEST_FILENAMES["labels"])
    split = read_json(output / MANIFEST_FILENAMES["splits"])
    lock = read_json(output / MANIFEST_FILENAMES["holdout_lock"])

    assert first["sample_count"] == 8
    assert first["split_counts"] == {"train": 2, "val": 2, "holdout": 4}
    assert len(rows) == len(labels) == 8
    for row in rows:
        assert not [
            name for name in REQUIRED_SAMPLE_FIELDS if name not in row
        ]
    assert {row["split"] for row in rows} == {"train", "val", "holdout"}
    assert all(row["license_status"] == "access_controlled" for row in rows)
    assert all(row["tool_versions"]["annotation_converter"] == row["annotation_version"] for row in rows)
    assert all(
        normalized_path.is_file()
        for normalized_path in (
            output / row["normalized_annotation_path"] for row in rows
        )
    )

    holdout_groups = {row["paper_id"] for row in rows if row["split"] == "holdout"}
    train_val_groups = {row["paper_id"] for row in rows if row["split"] != "holdout"}
    assert holdout_groups.isdisjoint(train_val_groups)
    assert split["holdout_group_expansion"]["added_sample_ids"] == [
        "matcurvs_l1__paper_a_2",
        "matcurvs_l1__paper_c_1",
    ]
    assert set(lock["locked_sample_ids"]) == {
        row["sample_id"] for row in rows if row["split"] == "holdout"
    }

    duplicate_report = read_json(output / MANIFEST_FILENAMES["duplicates"])
    assert duplicate_report["counts"]["exact_groups"] >= 1
    # Duplicate samples remain in the manifest for review; nothing is auto-deleted.
    assert len(rows) == 8

    validation = validate_governance_dataset(output, data_root=source)
    assert validation["ok"] is True
    assert validation["checked"]["samples"] == 8
    assert validation["checked"]["group_isolation"]["ok"] is True

    second = build_governance_dataset(
        data_root=source,
        output_dir=output,
        hold_file=holdout,
        seed=7,
        val_fraction=0.5,
        created_at=created_at,
    )
    assert second["dataset_digest"] == first["dataset_digest"]


def test_validator_detects_tampered_source_image(tmp_path: Path) -> None:
    source, holdout = _fixture_dataset(tmp_path)
    output = tmp_path / "governance"
    build_governance_dataset(
        data_root=source,
        output_dir=output,
        hold_file=holdout,
        seed=7,
        val_fraction=0.5,
        created_at="2026-12-24T00:00:00+00:00",
    )
    changed = source / "images" / "paper_b_1.png"
    image = cv2.imread(str(changed), cv2.IMREAD_COLOR)
    assert image is not None
    image[0, 0] = (1, 2, 3)
    cv2.imwrite(str(changed), image)

    validation = validate_governance_dataset(output, data_root=source)

    assert validation["ok"] is False
    codes = {error["code"] for error in validation["errors"]}
    assert "source_image_hash_mismatch" in codes


def test_holdout_expansion_and_unknown_ids_are_explicit(tmp_path: Path) -> None:
    source, holdout = _fixture_dataset(tmp_path)
    destination = tmp_path / "no_expand"

    with pytest.raises(SplitConfigurationError, match="holdout groups"):
        build_governance_dataset(
            data_root=source,
            output_dir=destination,
            hold_file=holdout,
            expand_holdout_groups=False,
        )
    with pytest.raises(SplitConfigurationError, match="not present"):
        plan_group_splits(
            [{
                "sample_id": "sample_1",
                "source_id": "source_1",
                "paper_id": "paper_1",
            }],
            holdout_ids=["missing_sample"],
            group_key="paper_id",
        )


def test_group_leakage_is_detected_across_any_two_splits() -> None:
    rows = [
        {"sample_id": "a", "paper_id": "paper_1", "split": "train"},
        {"sample_id": "b", "paper_id": "paper_1", "split": "val"},
    ]

    report = validate_group_isolation(rows, group_key="paper_id")

    assert report["ok"] is False
    assert report["overlaps"] == {"train_val": ["paper_1"]}
