from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from agent.training_data_gate import (
    TASK_CURVE_COUNT,
    TASK_FOREGROUND,
    TASK_INSTANCE_IDENTITY,
    TASK_LABEL_BINDING,
    TASK_X_AXIS,
    TrainingGatePolicy,
    select_training_record,
)


ROOT = Path(__file__).resolve().parents[2]


def _curve(
    *,
    label: str,
    y: float,
    confidence: float = 0.95,
    bridges: list[dict] | None = None,
    tangent_repairs: list[dict] | None = None,
) -> dict:
    return {
        "label": label,
        "confidence": confidence,
        "coordinate_space": "x_real_y_pixel",
        "pixel_points": [[float(x), y] for x in range(10)],
        "data_coverage": 1.0,
        "occlusion_bridges": bridges or [],
        "tangent_identity_repairs": tangent_repairs or [],
    }


def _record(*, curves: list[dict] | None = None, bindings: list[dict] | None = None) -> dict:
    return {
        "status": "ok",
        "coordinate_space": "x_real_y_pixel",
        "overall_confidence": 0.95,
        "calibration": {
            "x_axis_calibrated": True,
            "x_quality": {"calibrated": True, "confidence": 0.94},
        },
        "curve_completeness": {"passed": True},
        "count_resolution": {
            "confidence": 0.95,
            "auto_k_arbiter": {
                "margin": 0.65,
                "review_required": False,
            },
        },
        "curves": curves or [
            _curve(label="sample A", y=20.0),
            _curve(label="sample B", y=60.0),
        ],
        "semantic_context": {
            "series_bindings": bindings or [
                {
                    "curve_index": 1,
                    "series": "sample A",
                    "binding_confidence": 0.94,
                    "assignment_margin_px": 12.0,
                },
                {
                    "curve_index": 2,
                    "series": "sample B",
                    "binding_confidence": 0.93,
                    "assignment_margin_px": 10.0,
                },
            ],
        },
    }


def test_high_confidence_record_is_accepted_for_all_applicable_tasks() -> None:
    decision = select_training_record(_record(), panel_id="panel-a")

    assert decision["tier"] == "A"
    for task in (
        TASK_FOREGROUND,
        TASK_X_AXIS,
        TASK_CURVE_COUNT,
        TASK_LABEL_BINDING,
        TASK_INSTANCE_IDENTITY,
    ):
        assert decision["task_tiers"][task]["tier"] == "A"


def test_occlusion_bridge_points_are_explicitly_excluded_from_supervision() -> None:
    bridged = _curve(
        label="sample A",
        y=20.0,
        bridges=[{
            "left_x": 3.0,
            "right_x": 7.0,
            "residual_px": 0.8,
        }],
    )
    decision = select_training_record(
        _record(curves=[bridged, _curve(label="sample B", y=60.0)]),
        panel_id="panel-bridge",
    )
    audit = decision["curves"][0]

    assert audit["observed_point_indices"] == [0, 1, 2, 3, 7, 8, 9]
    assert audit["inferred_point_indices"] == [4, 5, 6]
    assert audit["exclude_occlusion_ranges"] == [[3.0, 7.0]]
    assert decision["task_tiers"][TASK_FOREGROUND]["tier"] == "B"


def test_tangent_identity_repair_blocks_instance_identity_but_not_union_mask() -> None:
    repaired = _curve(
        label="sample A",
        y=20.0,
        tangent_repairs=[{"switch_x": 5.0, "cost_gain_px": 4.0}],
    )
    decision = select_training_record(
        _record(curves=[repaired, _curve(label="sample B", y=60.0)]),
        panel_id="panel-tangent",
    )
    audit = decision["curves"][0]

    assert decision["task_tiers"][TASK_FOREGROUND]["tier"] == "A"
    assert decision["task_tiers"][TASK_INSTANCE_IDENTITY]["tier"] == "B"
    assert audit["identity_uncertain_from_x"] == 5.0
    assert audit["identity_supervision_allowed"] is False


def test_pixel_only_result_remains_usable_for_mask_but_not_x_axis() -> None:
    record = _record()
    record["coordinate_space"] = "pixel"
    record["calibration"] = {}
    for curve in record["curves"]:
        curve["coordinate_space"] = "pixel"

    decision = select_training_record(record, panel_id="panel-pixel")

    assert decision["task_tiers"][TASK_FOREGROUND]["tier"] == "A"
    assert decision["task_tiers"][TASK_X_AXIS]["tier"] == "C"
    assert TASK_FOREGROUND in decision["accepted_tasks"]
    assert TASK_X_AXIS not in decision["accepted_tasks"]
    assert decision["tier"] == "A"


def test_auto_k_low_margin_routes_count_and_mask_to_review() -> None:
    record = _record()
    record["count_resolution"]["auto_k_arbiter"] = {
        "margin": 0.08,
        "review_required": True,
    }
    decision = select_training_record(record, panel_id="panel-k")

    assert decision["task_tiers"][TASK_CURVE_COUNT]["tier"] == "B"
    assert decision["task_tiers"][TASK_FOREGROUND]["tier"] == "B"
    assert "auto_k_low_margin" in decision["task_tiers"][TASK_CURVE_COUNT]["reasons"]


def test_fallback_is_rejected_from_automatic_training() -> None:
    record = _record()
    record["fallback_used"] = True

    decision = select_training_record(record, panel_id="panel-fallback")

    assert decision["tier"] == "C"
    assert "fallback_used" in decision["task_tiers"][TASK_FOREGROUND]["reasons"]


def test_duplicate_label_binding_is_rejected_for_label_training() -> None:
    bindings = [
        {
            "curve_index": 1,
            "series": "same label",
            "binding_confidence": 0.95,
            "assignment_margin_px": 5.0,
        },
        {
            "curve_index": 1,
            "series": "same label",
            "binding_confidence": 0.94,
            "assignment_margin_px": 4.0,
        },
    ]
    decision = select_training_record(
        _record(bindings=bindings),
        panel_id="panel-labels",
    )

    assert decision["task_tiers"][TASK_LABEL_BINDING]["tier"] == "C"
    assert "duplicate_curve_label_binding" in decision["task_tiers"][TASK_LABEL_BINDING]["reasons"]
    assert "duplicate_bound_label" in decision["task_tiers"][TASK_LABEL_BINDING]["reasons"]


def test_cli_writes_accepted_review_and_rejected_manifests(tmp_path: Path) -> None:
    accepted = _record()
    accepted_path = tmp_path / "accepted.json"
    accepted_path.write_text(json.dumps(accepted), encoding="utf-8")
    review = _record()
    review["review_required"] = True
    review_path = tmp_path / "review.json"
    review_path.write_text(json.dumps(review), encoding="utf-8")
    rejected = _record()
    rejected["fallback_used"] = True
    rejected_path = tmp_path / "rejected.json"
    rejected_path.write_text(json.dumps(rejected), encoding="utf-8")
    output = tmp_path / "selection"

    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "select_training_data.py"),
            "--input",
            str(accepted_path),
            str(review_path),
            str(rejected_path),
            "--output",
            str(output),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    summary = json.loads(completed.stdout)

    assert summary["bucket_counts"] == {"A": 1, "B": 1, "C": 1}
    assert len((output / "accepted.jsonl").read_text().splitlines()) == 1
    assert len((output / "review_queue.jsonl").read_text().splitlines()) == 1
    assert len((output / "rejected.jsonl").read_text().splitlines()) == 1


def test_policy_thresholds_are_explicit_and_auditable() -> None:
    policy = TrainingGatePolicy(min_x_calibration_confidence=0.93)

    assert policy.as_dict()["min_x_calibration_confidence"] == 0.93
