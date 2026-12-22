from __future__ import annotations

import numpy as np

from mcp_servers.curve_tracking_utils import (
    CURVE_COUNT_ARBITER_SCHEMA,
    LABEL_ASSIGNMENT_SCHEMA,
    OCCLUSION_BRIDGE_SCHEMA,
    TANGENT_REPAIR_SCHEMA,
    arbitrate_curve_count_candidates,
    assign_labels_to_curves,
    merge_occluded_track_segments,
    resolve_tangent_identity_switches,
)


def _line_track(x0: int, x1: int, *, intercept: float, slope: float, label: str) -> dict:
    points = [
        [float(x), float(intercept + slope * (x - 30))]
        for x in range(x0, x1 + 1)
    ]
    return {
        "label": label,
        "pixel_points": points,
        "observations": len(points),
    }


def test_occluded_same_colour_segments_are_joined_with_audit() -> None:
    left = _line_track(30, 100, intercept=100.0, slope=0.12, label="fragment_a")
    right = _line_track(130, 240, intercept=100.0, slope=0.12, label="fragment_b")

    merged = merge_occluded_track_segments(
        [left, right],
        frame=(20, 20, 340, 200),
        max_gap_px=45,
    )

    assert len(merged) == 1
    track = merged[0]
    assert track["observations"] == left["observations"] + right["observations"]
    assert len(track["occlusion_bridges"]) == 1
    bridge = track["occlusion_bridges"][0]
    assert bridge["schema_version"] == OCCLUSION_BRIDGE_SCHEMA
    assert bridge["gap_px"] == 30.0
    assert bridge["interpolated_points"] >= 25
    assert bridge["residual_px"] < 1.0
    xs = np.asarray(track["pixel_points"], dtype=float)[:, 0]
    assert xs[0] == 30.0
    assert xs[-1] == 240.0
    assert np.all(np.diff(xs) == 1.0)


def test_occluded_merge_rejects_competing_curve_in_same_corridor() -> None:
    left = _line_track(30, 100, intercept=100.0, slope=0.0, label="left")
    right = _line_track(130, 240, intercept=100.0, slope=0.0, label="right")
    competing = _line_track(90, 145, intercept=102.0, slope=0.0, label="competing")

    tracks = merge_occluded_track_segments(
        [left, competing, right],
        frame=(20, 20, 340, 200),
        max_gap_px=45,
    )

    assert len(tracks) == 3


def test_tangent_identity_switch_repairs_swapped_tails() -> None:
    first_points = []
    second_points = []
    for x in range(40, 101):
        if x <= 77:
            first_y = 140.0 - 0.5 * (x - 40)
            second_y = 100.0 + 0.5 * (x - 40)
        elif x <= 82:
            first_y = 140.0 - 0.5 * (x - 40)
            second_y = 100.0 + 0.5 * (x - 40)
        else:
            # Swapped identities after tangency: track 1 gets the rising tail
            # and track 2 gets the falling tail.
            first_y = 100.0 + 0.5 * (x - 40)
            second_y = 140.0 - 0.5 * (x - 40)
        first_points.append([float(x), float(first_y)])
        second_points.append([float(x), float(second_y)])

    repaired = resolve_tangent_identity_switches(
        [
            {"label": "track_1", "pixel_points": first_points},
            {"label": "track_2", "pixel_points": second_points},
        ],
        frame=(20, 20, 340, 200),
    )

    by_label = {item["label"]: np.asarray(item["pixel_points"]) for item in repaired}
    assert by_label["track_1"][-1, 1] == 110.0
    assert by_label["track_2"][-1, 1] == 130.0
    assert len(repaired[0]["tangent_identity_repairs"]) == 1
    audit = repaired[0]["tangent_identity_repairs"][0]
    assert audit["schema_version"] == TANGENT_REPAIR_SCHEMA
    assert audit["overlap_points"] >= 3
    assert audit["cost_gain_px"] > 0.0


def test_curve_count_arbiter_retains_independent_primary_on_single_ocr_disagreement() -> None:
    result = arbitrate_curve_count_candidates(
        [
            {
                "source": "independent_lite_tracks",
                "count": 2,
                "confidence": 0.91,
            },
            {"source": "legend_ocr", "count": 3, "confidence": 0.78},
        ]
    )

    assert result["schema_version"] == CURVE_COUNT_ARBITER_SCHEMA
    assert result["selected"] == 2
    assert result["source"] == "independent_primary_confirmed"


def test_curve_count_arbiter_allows_high_confidence_multi_source_override() -> None:
    result = arbitrate_curve_count_candidates(
        [
            {
                "source": "independent_lite_tracks",
                "count": 2,
                "confidence": 0.55,
            },
            {"source": "legend_ocr", "count": 3, "confidence": 0.95},
            {"source": "cv_hue", "count": 3, "confidence": 0.95},
        ]
    )

    assert result["selected"] == 3
    assert result["source"] == "multi_source_consensus_override"
    assert result["scores"]["3"] > result["scores"]["2"]


def test_label_assignment_is_global_one_to_one() -> None:
    result = assign_labels_to_curves(
        np.asarray([[1.0, 2.0], [1.2, 100.0]], dtype=float),
        np.ones((2, 2), dtype=bool),
    )

    assert result["schema_version"] == LABEL_ASSIGNMENT_SCHEMA
    assert result["assignments"] == [(0, 1), (1, 0)]
    assert result["unmatched_labels"] == []
    assert result["unmatched_curves"] == []
