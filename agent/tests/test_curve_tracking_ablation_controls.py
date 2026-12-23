from __future__ import annotations

import json

import numpy as np
import pytest

from mcp_servers.curve_tracking_utils import (
    ABLATION_RULES_ENV,
    CONNECTION_FEATURE_NAMES,
    CONNECTION_MODEL_SCHEMA,
    assign_clusters_to_tracks,
    assign_labels_to_curves,
    arbitrate_curve_count_candidates,
    load_connection_model,
    matcurvs_rule_enabled,
    merge_occluded_track_segments,
    parse_disabled_rules,
    recover_curve_endpoints,
    resolve_tangent_identity_switches,
)


def _line(x0: int, x1: int, y: float) -> dict:
    return {
        "label": "line",
        "pixel_points": [[float(x), y] for x in range(x0, x1 + 1)],
        "observations": x1 - x0 + 1,
    }


def test_disable_rules_parser_is_canonical_and_unknown_safe() -> None:
    parsed = parse_disabled_rules(
        "tangent-identity, OCCLUSION_BRIDGING, unknown_rule"
    )
    assert parsed == {"tangent_identity", "occlusion_bridging"}
    assert "label_hungarian" in parse_disabled_rules("all")


def test_occlusion_and_tangent_rules_can_be_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    tracks = [_line(30, 100, 100.0), _line(130, 240, 100.0)]
    monkeypatch.setenv(ABLATION_RULES_ENV, "occlusion_bridging")
    merged = merge_occluded_track_segments(
        tracks,
        frame=(20, 20, 340, 200),
        max_gap_px=45,
    )
    assert len(merged) == 2
    assert all("occlusion_bridges" not in item for item in merged)

    monkeypatch.setenv(ABLATION_RULES_ENV, "tangent_identity")
    unchanged = resolve_tangent_identity_switches(tracks, frame=(20, 20, 340, 200))
    assert unchanged == tracks


def test_legacy_connection_and_cluster_paths_are_selectable(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    model_path = tmp_path / "curve_connection_scorer_v1.json"
    model_path.write_text(
        json.dumps({
            "schema_version": CONNECTION_MODEL_SCHEMA,
            "feature_names": list(CONNECTION_FEATURE_NAMES),
            "weights": [0.0] * len(CONNECTION_FEATURE_NAMES),
            "intercept": 0.0,
        }),
        encoding="utf-8",
    )
    monkeypatch.delenv(ABLATION_RULES_ENV, raising=False)
    assert load_connection_model(model_path) is not None

    monkeypatch.setenv(ABLATION_RULES_ENV, "connection_scorer")
    assert load_connection_model(model_path) is None
    assert matcurvs_rule_enabled("connection_scorer") is False

    monkeypatch.setenv(ABLATION_RULES_ENV, "global_cluster_assignment")
    active = [
        {"last_x": 100, "last_y": 100.0, "velocity": 0.0},
        {"last_x": 100, "last_y": 104.0, "velocity": 0.0},
    ]
    result = assign_clusters_to_tracks(
        active,
        [101.0, 103.0],
        column_x=102,
        plot_width=400,
        plot_height=200,
        max_jump=30,
        peak_jump=60,
        single_role_group=True,
    )
    assert result["method"] == "greedy_cluster_assignment"
    assert result["ablation_path"] == "greedy_cluster_assignment"
    assert result["shared"] == []


def test_endpoint_recovery_ablation_returns_original_points(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    points = np.asarray([[float(x), 50.0] for x in range(20, 120)], dtype=float)
    image = np.zeros((140, 160, 3), dtype=np.uint8)
    mask = np.zeros((140, 160), dtype=np.uint8)
    monkeypatch.setenv(ABLATION_RULES_ENV, "endpoint_recovery")
    recovered, audit = recover_curve_endpoints(
        image,
        mask,
        (10, 10, 150, 130),
        points,
    )
    assert np.asarray(recovered).tolist() == points.tolist()
    assert audit["front"]["reason"] == "ablation_disabled"
    assert audit["back"]["reason"] == "ablation_disabled"


def test_label_and_auto_k_ablation_keep_deterministic_fallbacks() -> None:
    monkeypatch = pytest.MonkeyPatch()
    try:
        monkeypatch.setenv(ABLATION_RULES_ENV, "label_hungarian")
        assignment = assign_labels_to_curves(
            np.asarray([[0.1, 5.0], [0.0, 0.2]], dtype=float),
            np.ones((2, 2), dtype=bool),
        )
        assert assignment["ablation_path"] == "greedy_label_assignment"
        assert len(assignment["assignments"]) == 2

        monkeypatch.setenv(ABLATION_RULES_ENV, "auto_k_arbiter")
        arbiter = arbitrate_curve_count_candidates(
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
        assert arbiter["source"] == "ablation_primary_only"
        assert arbiter["selected"] == 2
    finally:
        monkeypatch.undo()
