from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from mcp_servers.curve_tracking_utils import CONNECTION_FEATURE_NAMES
from matcurvs_patch.data_governance.contracts import write_json
from matcurvs_patch.model_optimization.tracking import (
    TrackSegment,
    _panel_context,
    _reconstruct_components,
    _split_polyline,
    build_panel_pairs,
    build_tracking_samples,
    evaluate_tracking_panel,
    load_governed_connection_model,
    pair_metrics,
)
from matcurvs_patch.model_optimization.tracking_training import (
    fit_connection_scorer_model,
    tracking_selection_key,
    validate_tracking_training_config,
)


class _TrackingView:
    def __init__(self, root: Path, rows: list[dict]) -> None:
        self.root = root
        self._rows = rows

    def records(self, split: str) -> list[dict]:
        return [dict(row) for row in self._rows if row["split"] == split]

    def image_path(self, row: dict) -> Path:
        return self.root / row["image"]

    def normalized_annotation_path(self, row: dict) -> Path:
        return self.root / row["annotation"]


def _write_tracking_fixture(tmp_path: Path) -> tuple[_TrackingView, list[dict]]:
    image = np.full((120, 260, 3), 255, dtype=np.uint8)
    curve_a = [[20 + index * 12, 35 + (index % 3)] for index in range(12)]
    curve_b = [[24 + index * 12, 82 - (index % 2)] for index in range(12)]
    cv2.polylines(
        image,
        [np.asarray(curve_a, dtype=np.int32).reshape(-1, 1, 2)],
        False,
        (30, 30, 220),
        2,
    )
    cv2.polylines(
        image,
        [np.asarray(curve_b, dtype=np.int32).reshape(-1, 1, 2)],
        False,
        (220, 60, 30),
        2,
    )
    annotation = {
        "schema_version": "mat-ai/normalized-annotation/v1",
        "axis": {
            "plot_boxes": [],
            "x_axis_line": [10, 110, 250, 110],
            "y_axis_line": [10, 10, 10, 110],
        },
        "curves": [
            {"curve_id": "curve_001", "pixel_points": curve_a},
            {"curve_id": "curve_002", "pixel_points": curve_b},
        ],
    }
    rows = []
    for index, split in enumerate(("train", "val", "holdout")):
        prefix = f"panel_{index}"
        image_path = tmp_path / f"{prefix}.png"
        annotation_path = tmp_path / f"{prefix}.json"
        cv2.imwrite(str(image_path), image)
        write_json(annotation_path, annotation)
        rows.append({
            "sample_id": f"{split}-sample",
            "paper_id": f"{split}-paper",
            "split": split,
            "image": image_path.name,
            "annotation": annotation_path.name,
            "difficulty_tags": ["multi_curve", "crossing", "long_curve"],
        })
    return _TrackingView(tmp_path, rows), rows


def test_split_polyline_produces_ordered_fragments_without_overlap() -> None:
    points = tuple((float(index * 10), float(index % 4)) for index in range(12))
    segments = _split_polyline("curve_001", 0, points)
    assert [segment.uid for segment in segments] == [
        "curve_001:chunk_0",
        "curve_001:chunk_1",
        "curve_001:chunk_2",
    ]
    assert [segment.chunk_index for segment in segments] == [0, 1, 2]
    assert all(len(segment.points) >= 2 for segment in segments)
    for left, right in zip(segments, segments[1:]):
        assert left.points[-1][0] < right.points[0][0]


def test_panel_pairs_are_complete_deduplicated_and_oracle_labeled(tmp_path: Path) -> None:
    view, rows = _write_tracking_fixture(tmp_path)
    pair_rows = build_panel_pairs(
        view,
        rows[0],
        split="train",
        max_gap_norm=100.0,
    )

    # Six fragments produce 15 unique unordered pairs; both non-adjacent
    # same-curve pairs remain explicit negatives instead of disappearing.
    assert len(pair_rows) == 15
    assert len({row["pair_key"] for row in pair_rows}) == len(pair_rows)
    positives = [row for row in pair_rows if row["label"] == 1]
    assert len(positives) == 4
    assert all(row["left_curve_id"] == row["right_curve_id"] for row in positives)
    assert all(
        int(row["right_id"].rsplit("_", 1)[-1])
        == int(row["left_id"].rsplit("_", 1)[-1]) + 1
        for row in positives
    )
    assert all(row["sample_id"] == "train-sample" for row in pair_rows)


def test_tracking_training_samples_only_read_requested_split(tmp_path: Path) -> None:
    view, rows = _write_tracking_fixture(tmp_path)
    samples = build_tracking_samples(view, split="train", negatives_per_positive=3)
    assert samples
    assert {row["sample_id"] for row in samples} == {"train-sample"}
    assert len({row["pair_key"] for row in samples}) == len(samples)
    assert sum(row["label"] == 1 for row in samples) == 4
    assert sum(row["label"] == 0 for row in samples) <= 12
    assert {row["split"] for row in samples} == {"train"}


def test_panel_context_uses_crop_local_geometry(tmp_path: Path) -> None:
    view, rows = _write_tracking_fixture(tmp_path)
    annotation_path = view.normalized_annotation_path(rows[0])
    annotation = json.loads(annotation_path.read_text(encoding="utf-8"))
    annotation["axis"]["plot_boxes"] = [[10, 10, 170, 110]]
    write_json(annotation_path, annotation)

    context = _panel_context(view, rows[0])
    assert context["source_crop_rect"] == (10, 10, 170, 110)
    assert context["crop_rect"] == (0, 0, 160, 100)
    assert context["segments"]
    assert all(
        0 <= point[0] <= 160 and 0 <= point[1] <= 100
        for segment in context["segments"]
        for point in segment.points
    )


def _constant_model(intercept: float) -> dict:
    return {
        "schema_version": "matcurvs/curve-connection-scorer/v1",
        "feature_names": list(CONNECTION_FEATURE_NAMES),
        "weights": [0.0] * len(CONNECTION_FEATURE_NAMES),
        "intercept": float(intercept),
        "metadata": {},
    }


def test_component_reconstruction_and_tracking_metrics(tmp_path: Path) -> None:
    view, rows = _write_tracking_fixture(tmp_path)
    context = _panel_context(view, rows[0])
    pair_rows = build_panel_pairs(view, rows[0], split="train")
    positive_rows = [row for row in pair_rows if row["label"] == 1]

    components = _reconstruct_components(
        context,
        positive_rows,
        model=_constant_model(10.0),
        threshold=0.5,
    )
    assert len(components) == 2
    assert all(len(component) == 3 for component in components)

    perfect = evaluate_tracking_panel(
        context,
        positive_rows,
        model=_constant_model(10.0),
        threshold=0.5,
    )
    assert perfect["curve_lr05"] == 1.0
    assert perfect["false_merge_rate"] == 0.0
    assert perfect["false_split_rate"] == 0.0
    assert perfect["track_continuity"] == 1.0

    disconnected = evaluate_tracking_panel(
        context,
        [],
        model=_constant_model(-10.0),
        threshold=0.5,
    )
    assert disconnected["false_merge_rate"] == 0.0
    assert disconnected["false_split_rate"] == 1.0
    assert disconnected["track_continuity"] < 1.0


def test_pair_metrics_respect_threshold_and_binary_ignorance() -> None:
    metrics = pair_metrics([1, 0, 1, 0], [0.8, 0.6, 0.4, 0.2], threshold=0.7)
    assert metrics["pair_accuracy"] == 0.75
    assert metrics["pair_roc_auc"] == 0.75
    empty_class = pair_metrics([1, 1], [0.8, 0.6])
    assert empty_class["pair_roc_auc"] == 0.5
    assert empty_class["pair_average_precision"] == 1.0


def test_governed_model_loading_is_independent_of_runtime_ablation(
    tmp_path: Path,
    monkeypatch,
) -> None:
    path = tmp_path / "scorer.json"
    write_json(path, _constant_model(1.0))
    monkeypatch.setenv("MATCURVS_DISABLE_RULES", "connection_scorer")
    model, digest, payload = load_governed_connection_model(path)
    assert len(digest) == 64
    assert model["intercept"] == 1.0
    assert payload["schema_version"] == "matcurvs/curve-connection-scorer/v1"


def test_connection_scorer_fit_exports_compatible_raw_weights() -> None:
    rows = []
    for index in range(12):
        positive = index < 6
        rows.append({
            "label": int(positive),
            "features": {
                "bias": 1.0,
                "dy_norm": 0.0 if positive else 1.0,
                "direction_mismatch": 0.0 if positive else 1.0,
                "gap_norm": 0.1 if positive else 0.8,
                "curvature_mismatch": 0.0 if positive else 1.0,
                "color_delta_norm": 0.0 if positive else 0.5,
                "width_delta_norm": 0.0,
                "overlap_fraction": 0.0,
            },
        })
    model = fit_connection_scorer_model(rows, c_value=0.05, seed=7)
    assert model["schema_version"] == "matcurvs/curve-connection-scorer/v1"
    assert model["feature_names"] == list(CONNECTION_FEATURE_NAMES)
    assert len(model["weights"]) == len(CONNECTION_FEATURE_NAMES)
    assert model["weights"][0] == 0.0
    assert model["metadata"]["training_pairs"] == 12
    assert model["metadata"]["positive_pairs"] == 6
    assert np.isfinite(model["intercept"])
    assert all(np.isfinite(model["weights"]))


def test_tracking_selection_key_never_uses_pair_accuracy_as_primary() -> None:
    low_curve = tracking_selection_key({
        "curve_lr05": 0.4,
        "pair_accuracy": 0.99,
        "track_continuity": 0.9,
    })
    high_curve = tracking_selection_key({
        "curve_lr05": 0.6,
        "pair_accuracy": 0.1,
        "track_continuity": 0.2,
    })
    assert high_curve > low_curve


def test_training_config_rejects_holdout_tuning(tmp_path: Path) -> None:
    config = json.loads(
        (Path(__file__).resolve().parents[2] / "configs/model_optimization/tracking_candidate_v1.json")
        .read_text(encoding="utf-8")
    )
    validated = validate_tracking_training_config(config)
    assert validated["dataset"]["fit_split"] == "train"
    bad = dict(config)
    bad["dataset"] = {**config["dataset"], "holdout_role": "tuning"}
    try:
        validate_tracking_training_config(bad)
    except ValueError as exc:
        assert getattr(exc, "code", "") == "tracking_training_holdout_policy_invalid"
    else:  # pragma: no cover - assertion guard
        raise AssertionError("holdout tuning config must be rejected")
