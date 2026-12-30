from __future__ import annotations

import cv2
import numpy as np
import pytest

from mcp_servers import matcurvs_tool
from mcp_servers.curve_tracking_utils import (
    ABLATION_RULES_ENV,
    EXPERIMENTAL_RULES,
    EXPERIMENTAL_RULES_ENV,
    STEEP_SEGMENT_DENSIFICATION_SCHEMA,
    densify_steep_track_segments,
    matcurvs_rule_disable_reason,
    matcurvs_rule_enabled,
    parse_disabled_rules,
    parse_enabled_experimental_rules,
)


def _steep_gap_fixture() -> tuple[np.ndarray, np.ndarray, list[list[float]]]:
    image = np.full((120, 120, 3), 255, dtype=np.uint8)
    path = np.asarray(
        [
            [48, 80],
            [47, 76],
            [47, 70],
            [48, 64],
            [50, 58],
            [53, 52],
            [53, 46],
            [51, 40],
            [50, 40],
        ],
        dtype=np.int32,
    )
    cv2.polylines(image, [path], False, (0, 0, 230), thickness=3)
    mask = np.zeros(image.shape[:2], dtype=bool)
    cv2.polylines(mask.view(np.uint8), [path], False, 1, thickness=3)
    points = [
        [float(x), 80.0]
        for x in range(40, 49)
    ] + [
        [50.0, 40.0],
        [51.0, 40.0],
        [52.0, 40.0],
        [53.0, 40.0],
        [54.0, 40.0],
    ]
    return image, mask, points


def _enable_steep_densification(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(EXPERIMENTAL_RULES_ENV, "steep_segment_densification")
    monkeypatch.delenv(ABLATION_RULES_ENV, raising=False)


def test_steep_densification_is_default_off_and_requires_explicit_opt_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image, mask, points = _steep_gap_fixture()
    monkeypatch.delenv(EXPERIMENTAL_RULES_ENV, raising=False)
    monkeypatch.delenv(ABLATION_RULES_ENV, raising=False)

    output, audit = densify_steep_track_segments(
        points,
        image,
        color_class="red",
        plot_frame=(10, 10, 110, 110),
        evidence_mask=mask,
    )

    assert matcurvs_rule_enabled("steep_segment_densification") is False
    assert matcurvs_rule_disable_reason("steep_segment_densification") == "experimental_disabled"
    assert output == points
    assert audit["applied"] is False
    assert audit["reason"] == "experimental_disabled"
    assert parse_enabled_experimental_rules("all") == set(EXPERIMENTAL_RULES)

    monkeypatch.setenv(EXPERIMENTAL_RULES_ENV, "steep_segment_densification")
    assert matcurvs_rule_enabled("steep_segment_densification") is True
    assert matcurvs_rule_disable_reason("steep_segment_densification") is None

    monkeypatch.setenv(ABLATION_RULES_ENV, "steep_segment_densification")
    assert matcurvs_rule_enabled("steep_segment_densification") is False
    assert matcurvs_rule_disable_reason("steep_segment_densification") == "ablation_disabled"


def test_rule_switch_isolated_in_trajectory_cache_fingerprint(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image_path = tmp_path / "curve.png"
    image = np.full((24, 24, 3), 255, dtype=np.uint8)
    assert cv2.imwrite(str(image_path), image)
    monkeypatch.setenv("MATCURVS_CACHE_ROOT", str(tmp_path / "cache"))
    monkeypatch.delenv(EXPERIMENTAL_RULES_ENV, raising=False)
    monkeypatch.delenv(ABLATION_RULES_ENV, raising=False)

    default_path = matcurvs_tool._trajectory_cache_path(
        str(image_path), 1, {}, False
    )
    monkeypatch.setenv(EXPERIMENTAL_RULES_ENV, "steep_segment_densification")
    opt_in_path = matcurvs_tool._trajectory_cache_path(
        str(image_path), 1, {}, False
    )
    monkeypatch.setenv(ABLATION_RULES_ENV, "steep_segment_densification")
    disabled_path = matcurvs_tool._trajectory_cache_path(
        str(image_path), 1, {}, False
    )

    assert default_path != opt_in_path
    assert default_path != disabled_path
    assert opt_in_path != disabled_path


def test_steep_gap_is_densified_only_along_same_colour_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image, mask, points = _steep_gap_fixture()
    _enable_steep_densification(monkeypatch)

    output, audit = densify_steep_track_segments(
        points,
        image,
        color_class="red",
        plot_frame=(10, 10, 110, 110),
        evidence_mask=mask,
    )

    assert len(output) > len(points)
    assert output[0] == points[0]
    assert output[-1] == points[-1]
    assert audit["schema_version"] == STEEP_SEGMENT_DENSIFICATION_SCHEMA
    assert audit["applied"] is True
    assert audit["gaps_checked"] == 1
    assert audit["gaps_densified"] == 1
    assert audit["inserted_points"] == len(output) - len(points)
    assert audit["reason"] == "same_colour_evidence_path"
    assert all(11 <= point[0] <= 109 and 11 <= point[1] <= 109 for point in output)


def test_no_same_colour_path_does_not_use_unsupported_linear_points(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image, _, points = _steep_gap_fixture()
    _enable_steep_densification(monkeypatch)
    disconnected = np.zeros(image.shape[:2], dtype=bool)
    disconnected[78:83, 46:51] = True
    disconnected[38:43, 48:53] = True

    output, audit = densify_steep_track_segments(
        points,
        image,
        color_class="red",
        plot_frame=(10, 10, 110, 110),
        evidence_mask=disconnected,
    )

    assert output == points
    assert audit["applied"] is False
    assert audit["gaps_checked"] == 1
    assert audit["gaps_densified"] == 0
    assert audit["reason"] == "no_verified_same_colour_path"


def test_steep_densification_ablation_returns_original_points(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image, mask, points = _steep_gap_fixture()
    monkeypatch.setenv(EXPERIMENTAL_RULES_ENV, "steep_segment_densification")
    monkeypatch.setenv(ABLATION_RULES_ENV, "steep_segment_densification")

    output, audit = densify_steep_track_segments(
        points,
        image,
        color_class="red",
        plot_frame=(10, 10, 110, 110),
        evidence_mask=mask,
    )

    assert output == points
    assert audit["applied"] is False
    assert audit["gaps_checked"] == 0
    assert audit["reason"] == "ablation_disabled"
    assert "steep_segment_densification" in parse_disabled_rules("all")


def test_smooth_curve_is_not_modified_or_forced_through_plot_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image, mask, points = _steep_gap_fixture()
    _enable_steep_densification(monkeypatch)
    smooth = [[float(x), 70.0 + 0.25 * x] for x in range(20, 80)]

    smooth_output, smooth_audit = densify_steep_track_segments(
        smooth,
        image,
        color_class="red",
        plot_frame=(10, 10, 110, 110),
        evidence_mask=mask,
    )
    framed_output, framed_audit = densify_steep_track_segments(
        points,
        image,
        color_class="red",
        plot_frame=(55, 10, 110, 110),
        evidence_mask=mask,
    )

    assert smooth_output == smooth
    assert smooth_audit["reason"] == "no_steep_gap"
    assert framed_output == points
    assert framed_audit["applied"] is False


def test_blocked_legend_or_text_box_breaks_the_candidate_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image, mask, points = _steep_gap_fixture()
    _enable_steep_densification(monkeypatch)

    output, audit = densify_steep_track_segments(
        points,
        image,
        color_class="red",
        plot_frame=(10, 10, 110, 110),
        evidence_mask=mask,
        blocked_boxes=[(40, 50, 60, 66)],
    )

    assert output == points
    assert audit["applied"] is False


def test_marker_only_curve_is_exempt_and_second_pass_is_idempotent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image, _, points = _steep_gap_fixture()
    _enable_steep_densification(monkeypatch)
    curve = {
        "pixel_points": points,
        "color_class": "red",
        "trace_kind": "marker_only",
        "coordinate_space": "pixel",
    }

    first = matcurvs_tool._densify_curves_steep_segments(
        image,
        [curve],
        plot_area=[10, 10, 110, 110],
    )[0]
    second = matcurvs_tool._densify_curves_steep_segments(
        image,
        [first],
        plot_area=[10, 10, 110, 110],
    )[0]

    assert first["pixel_points"] == points
    assert first["steep_segment_densification"]["reason"] == "marker_only_exempt"
    assert first["steep_segment_densification_checked"] is True
    assert second == first


def test_densification_updates_pixel_aliases_and_recalibrates_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image, _, points = _steep_gap_fixture()
    _enable_steep_densification(monkeypatch)
    curve = {
        "pixel_points": points,
        "points": points,
        "pixel_coordinates": points,
        "real_points": [[1.0, 2.0]],
        "x_real_y_pixel_points": [[1.0, 2.0]],
        "coordinate_space": "real",
        "color_class": "red",
        "pixel_fields_normalized": True,
    }

    updated = matcurvs_tool._densify_curves_steep_segments(
        image,
        [curve],
        plot_area=[10, 10, 110, 110],
    )[0]

    assert updated["steep_segment_densification"]["applied"] is True
    assert len(updated["pixel_points"]) > len(points)
    assert updated["pixel_points"] == updated["points"]
    assert updated["pixel_points"] == updated["pixel_coordinates"]
    assert updated["real_points"] == []
    assert updated["x_real_y_pixel_points"] == []
    assert updated["coordinate_space"] == "pixel"

    calibration = {
        "x": {
            "kind": "linear",
            "coefficients": [2.0, 0.0],
            "ticks": [
                {"pixel": 0.0, "value": 0.0},
                {"pixel": 10.0, "value": 20.0},
                {"pixel": 20.0, "value": 40.0},
            ],
        },
        "y": {"kind": "unavailable", "coefficients": [], "ticks": []},
        "diagnostics": {
            "x": {"synthetic_ticks_used": False},
            "y": {"synthetic_ticks_used": True},
        },
    }
    mapped, space = matcurvs_tool._map_curves_to_calibration(
        [updated],
        calibration,
    )
    assert space == "x_real_y_pixel"
    assert len(mapped[0]["x_real_y_pixel_points"]) == len(updated["pixel_points"])

    summarized = matcurvs_tool._summarize_curve_list(
        mapped,
        calibration,
    )
    assert summarized[0]["steep_segment_densification"] == (
        updated["steep_segment_densification"]
    )
