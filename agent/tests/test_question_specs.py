from __future__ import annotations

from scripts.export_matcurvs_question_specs import record_to_question_spec


def test_l2_qa_y_at_x_becomes_executable_question_spec() -> None:
    spec = record_to_question_spec({
        "item_id": "rig_q1",
        "set": "rigorous",
        "panel_id": "panel_1",
        "family": "XRD",
        "level": "A1",
        "task": "y_at_x",
        "question": "What is y at x=55.7?",
        "gt_answer": 22.5,
        "gt_source": "L1_manual",
        "curve_label": "Line_3",
        "x_query": 55.7,
    })
    assert spec["supported"] is True
    assert spec["engineering_task"]["operation"] == "curve.interpolate_y"
    assert spec["engineering_task"]["arguments"] == {
        "curve_label": "Line_3",
        "x_query": 55.7,
    }
    assert spec["requirements"]["requires_real_x"] is True
    assert spec["requirements"]["x_unit"] == "degree"
    assert spec["expected"]["value"] == 22.5


def test_l2_stacked_offset_maps_lower_and_upper_curves() -> None:
    spec = record_to_question_spec({
        "item_id": "rig_q4",
        "task": "stacked_intensity_offset",
        "family": "Raman",
        "curve_label_lower": "Line_1",
        "curve_label_upper": "Line_2",
        "gt_answer": 10.0,
    })
    assert spec["engineering_task"]["tool_task"] == "stacked_intensity_offset"
    assert spec["engineering_task"]["arguments"] == {
        "curve_label": "Line_1",
        "secondary_curve_label": "Line_2",
    }
    assert spec["requirements"]["required_curves"] == ["Line_1", "Line_2"]
