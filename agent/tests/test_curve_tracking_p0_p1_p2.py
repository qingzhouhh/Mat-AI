from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from mcp_servers import document_tool, matcurvs_tool
from mcp_servers.curve_tracking_utils import (
    CONNECTION_FEATURE_NAMES,
    CONNECTION_MODEL_SCHEMA,
    assign_clusters_to_tracks,
    default_connection_model,
    load_connection_model,
    recover_curve_endpoints,
    score_connection,
)
from mcp_servers.pdf_panel_geometry import select_plot_panel_boxes


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import train_connection_scorer as connection_trainer  # noqa: E402


def _draw_l_axes(
    image: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
) -> None:
    cv2.line(image, (x0, y0), (x0, y1), (20, 20, 20), 2)
    cv2.line(image, (x0, y1), (x1, y1), (20, 20, 20), 2)
    for value in np.linspace(x0 + 10, x1 - 10, 6):
        x = int(round(float(value)))
        cv2.line(image, (x, y1), (x, y1 + 6), (20, 20, 20), 1)
    for value in np.linspace(y0 + 10, y1 - 10, 5):
        y = int(round(float(value)))
        cv2.line(image, (x0 - 6, y), (x0, y), (20, 20, 20), 1)


def _two_plot_figure() -> np.ndarray:
    image = np.full((260, 520, 3), 255, dtype=np.uint8)
    _draw_l_axes(image, 40, 30, 240, 200)
    _draw_l_axes(image, 300, 30, 480, 200)
    for x in range(50, 230):
        y = int(150 - 40 * np.sin((x - 50) / 35.0))
        image[y : y + 2, x] = (200, 50, 50)
    for x in range(310, 470):
        y = int(160 - 30 * np.cos((x - 310) / 25.0))
        image[y : y + 2, x] = (50, 80, 200)
    return image


def test_axis_instance_graph_splits_two_plots() -> None:
    boxes, diagnostics = select_plot_panel_boxes(
        _two_plot_figure(),
        expected_panels=2,
    )
    assert len(boxes) == 2
    assert diagnostics["method"] == "axis_instance_graph_v1"
    assert diagnostics["selected_frame_count"] == 2
    left, right = sorted(boxes, key=lambda box: box[0])
    assert left[0] < 100 < left[2] < right[0] < 400 < right[2]


def test_axis_instance_graph_removes_outer_container() -> None:
    image = np.full((320, 560, 3), 255, dtype=np.uint8)
    cv2.rectangle(image, (15, 15), (545, 305), (30, 30, 30), 2)
    _draw_l_axes(image, 50, 50, 250, 230)
    _draw_l_axes(image, 320, 50, 520, 230)
    for x in range(60, 240):
        y = 160 + int(10 * np.sin(x / 20.0))
        image[y : y + 2, x] = (200, 40, 40)
    for x in range(330, 510):
        y = 150 + int(10 * np.cos(x / 20.0))
        image[y : y + 2, x] = (40, 60, 200)

    boxes, diagnostics = select_plot_panel_boxes(image, expected_panels=2)

    assert len(boxes) == 2
    assert diagnostics["selected_frame_count"] == 2
    # The outer illustration container must not swallow both charts.
    assert all((x1 - x0) < image.shape[1] * 0.72 for x0, _, x1, _ in boxes)


def test_axis_instance_graph_keeps_gridded_single_plot_whole() -> None:
    image = np.full((300, 420, 3), 255, dtype=np.uint8)
    _draw_l_axes(image, 50, 30, 370, 240)
    for x in range(90, 370, 50):
        cv2.line(image, (x, 30), (x, 240), (220, 220, 220), 1)
    for y in range(70, 240, 40):
        cv2.line(image, (50, y), (370, y), (220, 220, 220), 1)
    for x in range(60, 360):
        y = int(180 - 40 * np.sin(x / 40.0))
        image[y : y + 2, x] = (150, 40, 40)

    boxes, diagnostics = select_plot_panel_boxes(image, expected_panels=1)

    assert len(boxes) == 1
    assert diagnostics["selected_frame_count"] == 1
    x0, y0, x1, y1 = boxes[0]
    assert x0 < 50 and x1 > 370 and y0 < 30 and y1 > 240


def test_document_panel_router_prefers_axis_instance_graph(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image_path = tmp_path / "compound.png"
    assert cv2.imwrite(str(image_path), _two_plot_figure())
    monkeypatch.setattr(
        document_tool,
        "_axis_yolo_panel_boxes",
        lambda *_args, **_kwargs: ([], "axis_yolo_empty"),
    )

    diagnostics: dict = {}
    panels, route = document_tool._segment_figure_panels(
        str(image_path),
        tmp_path / "panels",
        expected_panels=2,
        diagnostics_out=diagnostics,
    )

    assert route.startswith("axis_instance_graph")
    assert len(panels) == 2
    assert all(path.is_file() for path in panels)
    assert diagnostics["selected_source"] == route
    assert diagnostics["axis_instance"]["selected_frame_count"] == 2


def _flat_curve_mask() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    height, width = 220, 360
    image = np.full((height, width, 3), 255, dtype=np.uint8)
    mask = np.zeros((height, width), dtype=np.uint8)
    for x in range(24, 324):
        mask[120:122, x] = 255
        image[120:122, x] = (200, 60, 60)
    return image, mask, np.asarray(
        [[float(x), 120.5] for x in range(28, 320)],
        dtype=float,
    )


def test_endpoint_recovery_extends_short_truncated_ends() -> None:
    image, mask, points = _flat_curve_mask()

    recovered, audit = recover_curve_endpoints(
        image,
        mask,
        (20, 20, 340, 195),
        points,
    )

    assert recovered[0][0] == pytest.approx(24.0)
    assert recovered[-1][0] == pytest.approx(323.0)
    assert audit["front"]["applied"] is True
    assert audit["back"]["applied"] is True
    assert audit["front"]["recovered_px"] == 4
    assert audit["back"]["recovered_px"] == 4


def test_endpoint_recovery_does_not_cross_vertical_axis_barrier() -> None:
    image, mask, _ = _flat_curve_mask()
    mask[:, 79] = 255
    points = np.asarray([[float(x), 120.5] for x in range(80, 320)], dtype=float)

    recovered, audit = recover_curve_endpoints(
        image,
        mask,
        (20, 20, 340, 195),
        points,
    )

    assert recovered[0][0] == pytest.approx(80.0)
    assert audit["front"]["applied"] is False
    assert audit["front"]["reason"] == "vertical_axis_barrier"


def test_endpoint_recovery_does_not_extend_without_same_colour_evidence() -> None:
    image = np.full((220, 360, 3), 255, dtype=np.uint8)
    mask = np.zeros((220, 360), dtype=np.uint8)
    mask[120:122, 80:280] = 255
    image[120:122, 80:280] = (200, 60, 60)
    points = np.asarray([[float(x), 120.5] for x in range(80, 280)], dtype=float)

    recovered, audit = recover_curve_endpoints(
        image,
        mask,
        (20, 20, 340, 195),
        points,
    )

    assert recovered[0][0] == pytest.approx(80.0)
    assert recovered[-1][0] == pytest.approx(279.0)
    assert audit["front"]["applied"] is False
    assert audit["back"]["applied"] is False


def test_global_assignment_shares_crossing_cluster() -> None:
    active = [
        {"last_y": 100.0, "last_x": 100, "velocity": 2.0},
        {"last_y": 140.0, "last_x": 100, "velocity": -2.0},
        {"last_y": 165.0, "last_x": 100, "velocity": -1.0},
    ]

    result = assign_clusters_to_tracks(
        active,
        [130.0],
        column_x=110,
        plot_width=300,
        plot_height=220,
        max_jump=40.0,
        peak_jump=62.0,
        single_role_group=False,
    )

    assert result["ambiguous_overlap"] is True
    assert len(result["assignments"]) == 1
    assert len(result["shared"]) == 2
    assert result["unmatched_tracks"] == []
    assert len(result["assignments"]) + len(result["shared"]) == 3


def test_global_assignment_keeps_identity_after_curve_crossing() -> None:
    height, width = 220, 360
    image = np.full((height, width, 3), 255, dtype=np.uint8)
    mask = np.zeros((height, width), dtype=np.uint8)
    xs = np.arange(40, 321)
    wave = np.sin((xs - 40) / 280.0 * np.pi)
    first_y = np.rint(110 - 22 * wave).astype(int)
    second_y = np.rint(110 + 22 * wave).astype(int)
    for x, first, second in zip(xs, first_y, second_y):
        mask[first - 1 : first + 2, int(x)] = 255
        mask[second - 1 : second + 2, int(x)] = 255
        image[first - 1 : first + 2, int(x)] = (200, 50, 50)
        image[second - 1 : second + 2, int(x)] = (200, 50, 50)

    tracks = matcurvs_tool._trace_mask_tracks(
        image,
        mask,
        (20, 20, 340, 195),
        family="red",
        expected_count=2,
        max_tracks=4,
        color_group_id="color_group_1",
        connection_model=default_connection_model(),
    )

    assert len(tracks) == 2
    for track in tracks:
        points = np.asarray(track["pixel_points"], dtype=float)
        expected_first = np.interp(points[:, 0], xs, first_y)
        expected_second = np.interp(points[:, 0], xs, second_y)
        max_error = min(
            float(np.max(np.abs(points[:, 1] - expected_first))),
            float(np.max(np.abs(points[:, 1] - expected_second))),
        )
        assert max_error < 8.0
        assert track["tracking_assignment"]["method"] == (
            "hungarian_velocity_with_shared_crossing"
        )
        seen_methods = track["tracking_assignment"][
            "assignment_methods_seen"
        ]
        assert set(seen_methods) == {
            "hungarian_velocity_with_shared_crossing",
        }
        assert seen_methods["hungarian_velocity_with_shared_crossing"] > 0
        assert track["tracking_assignment"]["connection_model_used"] is True
        assert track["endpoint_recovery"]["schema_version"] == (
            "matcurvs/endpoint-recovery/v1"
        )


def test_global_assignment_leaves_new_cluster_unmatched() -> None:
    active = [{"last_y": 100.0, "last_x": 100, "velocity": 0.0}]

    result = assign_clusters_to_tracks(
        active,
        [101.0, 180.0],
        column_x=101,
        plot_width=300,
        plot_height=220,
        max_jump=25.0,
        peak_jump=55.0,
        single_role_group=False,
    )

    assert result["assignments"] == [(0, 0)]
    assert result["unmatched_clusters"] == [1]


def test_connection_model_loads_and_missing_or_invalid_falls_back(
    tmp_path: Path,
) -> None:
    assert load_connection_model(tmp_path / "missing.json") is None

    invalid_json = tmp_path / "invalid.json"
    invalid_json.write_text("{not-json", encoding="utf-8")
    assert load_connection_model(invalid_json) is None

    bad_shape = tmp_path / "bad-shape.json"
    bad_shape.write_text(
        json.dumps({
            "schema_version": CONNECTION_MODEL_SCHEMA,
            "feature_names": list(CONNECTION_FEATURE_NAMES),
            "weights": [1.0, 2.0],
            "intercept": 0.0,
        }),
        encoding="utf-8",
    )
    assert load_connection_model(bad_shape) is None

    valid = tmp_path / "valid.json"
    valid.write_text(
        json.dumps({
            "schema_version": CONNECTION_MODEL_SCHEMA,
            "feature_names": list(CONNECTION_FEATURE_NAMES),
            "weights": [0.0, -1.0, -1.0, -0.2, -0.3, -0.4, 0.0, 0.0],
            "intercept": 1.2,
            "metadata": {"test": True},
        }),
        encoding="utf-8",
    )
    model = load_connection_model(valid)
    assert model is not None
    assert model["weights"][1] == pytest.approx(-1.0)

    features = {
        name: 0.1 for name in CONNECTION_FEATURE_NAMES
    }
    deterministic = score_connection(features, None)
    trained = score_connection(features, model)
    assert 0.0 <= deterministic <= 1.0
    assert 0.0 <= trained <= 1.0
    assert deterministic != pytest.approx(trained)


def test_summary_preserves_tracking_and_endpoint_audit() -> None:
    points = [[float(x), 100.0 + x * 0.2] for x in range(20, 120, 4)]
    audited = matcurvs_tool._summarize_curve_list(
        [
            {
                "pixel_points": points,
                "coordinate_space": "pixel",
                "tracking_assignment": {
                    "schema_version": "matcurvs/track-assignment/v1",
                    "method": "hungarian_velocity_with_shared_crossing",
                    "connection_model_used": True,
                },
                "endpoint_recovery": {
                    "schema_version": "matcurvs/endpoint-recovery/v1",
                    "front": {"applied": False},
                    "back": {"applied": False},
                },
            }
        ],
        {"coordinate_space": "pixel"},
    )

    assert audited[0]["tracking_assignment"]["connection_model_used"] is True
    assert audited[0]["endpoint_recovery"]["schema_version"] == (
        "matcurvs/endpoint-recovery/v1"
    )


def test_instance_router_count_conflict_only_escalates_on_mismatch() -> None:
    conflict = {
        "selected": "baseline",
        "status": "error",
        "error": "RuntimeError: instance curve count mismatch: 1/2",
    }
    assert matcurvs_tool._instance_router_requires_foreground_rescue(
        conflict
    ) is True

    for non_conflict in (
        None,
        {},
        {"status": "ok"},
        {"selected": "instance"},
        {
            "status": "error",
            "error": "RuntimeError: cuda out of memory",
        },
    ):
        assert matcurvs_tool._instance_router_requires_foreground_rescue(
            non_conflict
        ) is False


def _synthetic_panel(
    image_id: str,
    paper_id: str,
    *,
    split: str = "train",
) -> dict:
    first = [[float(x), 100.0 + 6.0 * np.sin(x / 14.0)] for x in range(10, 150, 2)]
    second = [[float(x), 135.0 - 5.0 * np.sin(x / 16.0)] for x in range(10, 150, 2)]
    return {
        "image_id": image_id,
        "paper_id": paper_id,
        "split": split,
        "image_width": 180.0,
        "image_height": 180.0,
        "instances": [
            {"polyline": first, "color_lab": [50.0, 128.0, 128.0]},
            {"polyline": second, "color_lab": [70.0, 128.0, 128.0]},
        ],
    }


def test_connection_training_samples_exclude_hold_and_train_grouped_model() -> None:
    panels = [
        _synthetic_panel(f"paper_{index}_1", f"paper_{index}")
        for index in range(8)
    ]
    panels.append(_synthetic_panel("hold_paper_1", "hold_paper", split="hold"))

    features, labels, groups, stats = connection_trainer.build_connection_samples(
        panels,
        excluded_panel_ids={"hold_paper_1"},
        excluded_paper_ids={"hold_paper"},
    )

    assert features.shape[1] == len(CONNECTION_FEATURE_NAMES)
    assert set(labels.tolist()) == {0, 1}
    assert "hold_paper" not in set(groups.tolist())
    assert stats["skipped_hold_panels"] == 1
    assert stats["used_papers"] == 8

    model_payload, metrics = connection_trainer.train_connection_model(
        features,
        labels,
        groups,
        folds=2,
        regularization_c=0.05,
        weight_clip=8.0,
        seed=42,
    )

    assert model_payload["schema_version"] == CONNECTION_MODEL_SCHEMA
    assert model_payload["feature_names"] == list(CONNECTION_FEATURE_NAMES)
    assert len(model_payload["weights"]) == len(CONNECTION_FEATURE_NAMES)
    assert np.all(np.isfinite(model_payload["weights"]))
    assert np.isfinite(model_payload["intercept"])
    assert metrics["grouped_cv"]["roc_auc"] >= 0.5
    assert len(metrics["folds"]) == 2

