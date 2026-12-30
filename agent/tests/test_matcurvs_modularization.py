from __future__ import annotations

from mcp_servers import matcurvs_output_adapter
from mcp_servers import matcurvs_plottracer_adapter
from mcp_servers import matcurvs_tool
from mcp_servers import matcurvs_tool_contract


def test_matcurvs_facade_reexports_extracted_contract_helpers() -> None:
    assert matcurvs_tool._json_default is matcurvs_tool_contract.json_default
    assert (
        matcurvs_tool._retryable_process_error
        is matcurvs_tool_contract.retryable_process_error
    )
    assert (
        matcurvs_tool._curve_degradation_reasons
        is matcurvs_tool_contract.curve_degradation_reasons
    )
    assert matcurvs_tool._result is matcurvs_tool_contract.tool_result


def test_extracted_contract_builds_degraded_envelope() -> None:
    envelope = matcurvs_tool_contract.tool_result(
        "extract_curves",
        {"curve_count": 2},
        {
            "calibration": {
                "x_axis_calibrated": False,
                "coordinate_space": "pixel",
            },
            "curves": [],
        },
        "matcurvs_lite",
        "pixel-only",
        status="degraded",
    )
    assert envelope["status"] == "degraded"
    assert envelope["result"]["degradation_reasons"] == [
        "x_axis_calibration_failed",
        "pixel_coordinates_only",
    ]


def test_output_adapter_preserves_coordinate_spaces() -> None:
    summary = matcurvs_output_adapter.summarize_curve_list(
        [{
            "coordinate_space": "x_real_y_pixel",
            "real_points": [[105.9, -173.5]],
            "pixel_points": [[63.5, 173.5]],
        }],
        {"coordinate_space": "x_real_y_pixel"},
    )
    assert summary[0]["real_points"] == []
    assert summary[0]["x_real_y_pixel_points"] == [[105.9, 173.5]]
    assert summary[0]["pixel_points"] == [[63.5, 173.5]]


def test_plottracer_adapter_can_be_imported_independently() -> None:
    assert (
        matcurvs_tool._plottracer_legend_masks
        is matcurvs_plottracer_adapter.plottracer_legend_masks
    )
    disabled = matcurvs_plottracer_adapter.plottracer_legend_masks(
        "unused.png",
        {"use_legend_mask": False},
    )
    assert disabled == {
        "enabled": False,
        "boxes": [],
        "status": "disabled",
    }
