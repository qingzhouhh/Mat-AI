from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from matcurvs_patch.data_governance.contracts import (
    sha256_file,
    stable_sha256,
    write_json,
)
from matcurvs_patch.model_optimization.embedding import (
    _annotation_curve_points,
    _panel_metrics,
    _rasterize,
    validate_embedding_records,
)
from matcurvs_patch.model_optimization.synthetic import (
    build_synthetic_usage_snapshot,
    load_versioned_synthetic_dataset,
    stratified_synthetic_sample,
)


def _two_curve_annotation(*, normalized: bool = True) -> dict:
    curves = [
        [[25, 32], [80, 32], [135, 32]],
        [[30, 80], [90, 78], [140, 82]],
    ]
    if normalized:
        return {
            "schema_version": "mat-ai/normalized-annotation/v1",
            "axis": {
                "plot_boxes": [[10, 10, 140, 90]],
                "x_axis_line": [10, 90, 140, 90],
                "y_axis_line": [10, 10, 10, 90],
            },
            "curves": [
                {"curve_id": f"curve_{index}", "pixel_points": points}
                for index, points in enumerate(curves, 1)
            ],
        }
    return {
        "axis_detection": {
            "x_axis_line": [10, 90, 140, 90],
            "y_axis_line": [10, 10, 10, 90],
        },
        "lines": {
            f"Line_{index}": {
                "points": [{"pixel": point} for point in points],
            }
            for index, points in enumerate(curves, 1)
        },
    }


def _perfect_prediction(shape: tuple[int, int]) -> dict[str, np.ndarray]:
    height, width = shape
    first_points = [[15, 22], [70, 22], [125, 22]]
    second_points = [[20, 70], [80, 68], [130, 72]]
    first = _rasterize(first_points, shape, thickness=5)
    second = _rasterize(second_points, shape, thickness=5)
    foreground = (first | second).astype(np.float32)
    embeddings = np.zeros((2, height, width), dtype=np.float32)
    embeddings[0, first] = 1.0
    embeddings[1, second] = 1.0
    centerline = (
        _rasterize(first_points, shape, thickness=1)
        | _rasterize(second_points, shape, thickness=1)
    ).astype(np.float32)
    return {
        "foreground_probability": foreground,
        "embeddings": embeddings,
        "centerline_probability": centerline,
    }


def test_embedding_annotation_adapter_supports_normalized_and_legacy_formats() -> None:
    normalized = _annotation_curve_points(_two_curve_annotation(normalized=True))
    legacy = _annotation_curve_points(_two_curve_annotation(normalized=False))
    assert normalized == legacy
    assert [len(points) for points in normalized] == [3, 3]


def test_oracle_k_metrics_report_lr_05_06_07_and_purity() -> None:
    crop_rect = (10, 10, 150, 100)
    annotation = _two_curve_annotation(normalized=True)
    local = _perfect_prediction((90, 140))
    result = _panel_metrics(
        sample_id="sample-a",
        paper_id="paper-a",
        difficulty_tags=["crossing"],
        crop=np.zeros((90, 140, 3), dtype=np.uint8),
        annotation=annotation,
        crop_rect=crop_rect,
        prediction=local,
        foreground_threshold=0.5,
    )
    assert result["embedding_lr05"] == pytest.approx(1.0)
    assert result["embedding_lr06"] == pytest.approx(1.0)
    assert result["embedding_lr07"] == pytest.approx(1.0)
    assert result["instance_purity"] == pytest.approx(1.0)
    assert result["centerline_f1"] == pytest.approx(1.0)


@pytest.mark.parametrize("normalized", [True, False])
def test_validate_embedding_records_uses_shared_path_for_governed_and_legacy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    normalized: bool,
) -> None:
    import torch

    image = np.zeros((110, 170, 3), dtype=np.uint8)
    image_path = tmp_path / "panel.png"
    assert cv2.imwrite(str(image_path), image)
    annotation = _two_curve_annotation(normalized=normalized)
    annotation_path = tmp_path / "annotation.json"
    write_json(annotation_path, annotation)

    class TinyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros(1))

    def fake_infer(model, crop, *, image_size, device, foreground_mode):
        return _perfect_prediction(crop.shape[:2])

    monkeypatch.setattr(
        "matcurvs_patch.model_optimization.embedding._infer",
        fake_infer,
    )
    summary, rows = validate_embedding_records(
        TinyModel(),
        [{
            "sample_id": "panel-a",
            "paper_id": "paper-a",
            "image_path": image_path,
            "annotation_path": annotation_path,
            "difficulty_tags": ["low_resolution"],
        }],
        image_size=96,
        foreground_threshold=0.5,
        foreground_mode="query",
    )
    assert rows and summary["embedding_lr05"] == pytest.approx(1.0)
    assert summary["centerline_f1"] == pytest.approx(1.0)
    assert set(summary) >= {"embedding_lr05", "embedding_lr06", "embedding_lr07"}


def _synthetic_fixture(tmp_path: Path, *, escape: bool = False) -> Path:
    root = tmp_path / "synthetic"
    (root / "images").mkdir(parents=True)
    (root / "annotations").mkdir(parents=True)
    (root / "masks").mkdir(parents=True)
    image = np.zeros((80, 100, 3), dtype=np.uint8)
    cv2.imwrite(str(root / "images" / "one.png"), image)
    annotation = {"schema_version": "mat-ai/annotation/v1", "curves": []}
    write_json(root / "annotations" / "one.json", annotation)
    mask = np.zeros((80, 100), dtype=np.uint8)
    cv2.imwrite(str(root / "masks" / "one.png"), mask)
    rows = [{
        "sample_id": "synthetic-one",
        "scenario": "crossing",
        "curve_count": 2,
        "task_labels": ["foreground", "instance", "trajectory"],
        "image_path": "../outside.png" if escape else "images/one.png",
        "foreground_mask_path": "masks/one.png",
        "annotation_path": "annotations/one.json",
    }]
    rows_path = root / "manifest.jsonl"
    rows_path.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )
    manifest = {
        "schema_version": "mat-ai/synthetic-dataset/v1",
        "sample_count": len(rows),
        "manifest_sha256": sha256_file(rows_path),
    }
    manifest["dataset_digest"] = stable_sha256(manifest)
    write_json(root / "dataset_manifest.json", manifest)
    return root


@pytest.mark.parametrize("escape", [False, True])
def test_versioned_synthetic_loader_enforces_paths_and_snapshot(
    tmp_path: Path,
    escape: bool,
) -> None:
    root = _synthetic_fixture(tmp_path, escape=escape)
    if escape:
        with pytest.raises(ValueError, match="escapes"):
            load_versioned_synthetic_dataset(
                root,
                required_task="instance",
                require_foreground_mask=True,
                require_annotation=True,
            )
        return
    rows, descriptor = load_versioned_synthetic_dataset(
        root,
        required_task="instance",
        require_foreground_mask=True,
        require_annotation=True,
    )
    selected = stratified_synthetic_sample(rows, limit=1, seed=7)
    snapshot = build_synthetic_usage_snapshot(
        selected,
        [descriptor],
        limit=1,
        seed=7,
        task="embedding_centerline",
    )
    assert snapshot["selected_samples"] == 1
    assert snapshot["schema_version"] == "mat-ai/synthetic-usage-snapshot/v1"
    assert snapshot["snapshot_digest"] == stable_sha256({
        key: value for key, value in snapshot.items() if key != "snapshot_digest"
    })
