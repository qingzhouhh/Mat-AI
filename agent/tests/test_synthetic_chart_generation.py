from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from matcurvs_patch.data_governance.contracts import (
    ANNOTATION_SCHEMA,
    read_json,
    read_jsonl,
)
from matcurvs_patch.data_governance.synthetic import (
    SCENARIOS,
    generate_synthetic_dataset,
    plan_synthetic_dataset,
)


def test_synthetic_dataset_is_reproducible_and_byte_stable(tmp_path: Path) -> None:
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"

    first = generate_synthetic_dataset(first_dir, sample_count=12, seed=42)
    second = generate_synthetic_dataset(second_dir, sample_count=12, seed=42)

    assert first["dataset_digest"] == second["dataset_digest"]
    assert (first_dir / "manifest.jsonl").read_bytes() == (
        second_dir / "manifest.jsonl"
    ).read_bytes()
    assert set(first["scenario_counts"]) == set(SCENARIOS)


def test_synthetic_assets_masks_centerlines_and_annotations_align(tmp_path: Path) -> None:
    output = tmp_path / "synthetic"
    result = generate_synthetic_dataset(output, sample_count=12, seed=42)
    rows = read_jsonl(output / "manifest.jsonl")

    tags: set[str] = set()
    for row in rows:
        image = cv2.imread(str(output / row["image_path"]), cv2.IMREAD_COLOR)
        foreground = cv2.imread(
            str(output / row["foreground_mask_path"]),
            cv2.IMREAD_GRAYSCALE,
        )
        annotation = read_json(output / row["annotation_path"])
        assert image is not None
        assert foreground is not None
        assert annotation["schema_version"] == ANNOTATION_SCHEMA
        assert image.shape[:2] == foreground.shape
        assert image.shape[1] == row["image_width"]
        assert image.shape[0] == row["image_height"]
        assert annotation["curve_count"] == row["curve_count"]

        union = np.zeros_like(foreground)
        for curve in annotation["curves"]:
            mask = cv2.imread(str(output / curve["mask_path"]), cv2.IMREAD_GRAYSCALE)
            centerline = cv2.imread(
                str(output / curve["centerline_path"]),
                cv2.IMREAD_GRAYSCALE,
            )
            assert mask is not None and centerline is not None
            assert mask.shape == foreground.shape
            assert int((mask > 0).sum()) > 0
            assert int((centerline > 0).sum()) > 0
            assert int(((centerline > 0) & (mask == 0)).sum()) == 0
            union = cv2.bitwise_or(union, mask)
        assert np.array_equal(union, foreground)

        normalized = annotation
        assert normalized["generation_params"]["seed"] == 42
        assert normalized["foreground_mask_path"] == row["foreground_mask_path"]
        tags.update(normalized["difficulty_tags"])

    expected_tags = {
        "same_color",
        "crossing",
        "occluded",
        "long_occlusion",
        "broken_curve",
        "dashed",
        "dotted",
        "multi_panel",
        "log_axis",
        "dense_legend",
        "high_noise",
        "low_resolution",
    }
    assert expected_tags <= tags
    assert result["curve_count"] == sum(row["curve_count"] for row in rows)


def test_synthetic_seed_changes_rendering_and_manifest(tmp_path: Path) -> None:
    first = generate_synthetic_dataset(tmp_path / "seed_1", sample_count=4, seed=1)
    second = generate_synthetic_dataset(tmp_path / "seed_2", sample_count=4, seed=2)

    assert first["dataset_digest"] != second["dataset_digest"]
    assert first["sample_count"] == second["sample_count"] == 4


def test_parallel_sharded_generation_matches_sequential_output(
    tmp_path: Path,
) -> None:
    sequential_dir = tmp_path / "sequential"
    parallel_dir = tmp_path / "parallel"

    sequential = generate_synthetic_dataset(
        sequential_dir,
        sample_count=24,
        seed=42,
        shard_size=10,
        workers=1,
    )
    parallel = generate_synthetic_dataset(
        parallel_dir,
        sample_count=24,
        seed=42,
        shard_size=10,
        workers=2,
    )

    assert sequential["dataset_digest"] == parallel["dataset_digest"]
    assert sequential["payload_bytes"] == parallel["payload_bytes"]
    assert parallel["workers_used"] == 2
    assert (sequential_dir / "manifest.jsonl").read_bytes() == (
        parallel_dir / "manifest.jsonl"
    ).read_bytes()
    assert len(list((parallel_dir / "manifest_shards").glob("*.jsonl"))) == 3


def test_plan_dry_run_resume_and_configuration_change(tmp_path: Path) -> None:
    output = tmp_path / "planned"
    plan = plan_synthetic_dataset(
        sample_count=24,
        seed=42,
        shard_size=10,
        output_dir=output,
    )

    assert plan["dry_run"] is True
    assert plan["sample_count"] == 24
    assert plan["shard_count"] == 3
    assert plan["curve_count"] > 0
    assert plan["disk_ok"] is True
    assert not output.exists()

    generated = generate_synthetic_dataset(
        output,
        sample_count=24,
        seed=42,
        shard_size=10,
        workers=1,
    )
    resumed = generate_synthetic_dataset(
        output,
        sample_count=24,
        seed=42,
        shard_size=10,
        workers=2,
        resume=True,
    )

    assert resumed["dataset_digest"] == generated["dataset_digest"]
    assert resumed["resumed_shards"] == 3
    assert resumed["resumed_samples"] == 24

    expanded = generate_synthetic_dataset(
        output,
        sample_count=30,
        seed=42,
        shard_size=10,
        workers=1,
        resume=True,
    )
    assert expanded["resumed_shards"] == 2
    assert expanded["resumed_samples"] == 20

    changed_layout = generate_synthetic_dataset(
        output,
        sample_count=30,
        seed=42,
        shard_size=20,
        workers=1,
        resume=True,
    )
    assert changed_layout["resumed_shards"] == 0
    assert changed_layout["resumed_samples"] == 0

    changed_seed = generate_synthetic_dataset(
        output,
        sample_count=30,
        seed=43,
        shard_size=10,
        workers=1,
        resume=True,
    )
    assert changed_seed["resumed_shards"] == 0
    assert changed_seed["dataset_digest"] != generated["dataset_digest"]


def test_disk_guard_stops_generation_before_writing(tmp_path: Path) -> None:
    output = tmp_path / "blocked"

    with pytest.raises(RuntimeError, match="insufficient disk"):
        generate_synthetic_dataset(
            output,
            sample_count=24,
            seed=42,
            shard_size=10,
            max_disk_fraction=1e-12,
        )

    assert not output.exists()
