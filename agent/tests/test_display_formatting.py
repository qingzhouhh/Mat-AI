from __future__ import annotations

import pytest

from agent.core import MaterialsAgent
from agent.display_formatting import display_unit, format_display_units


@pytest.mark.parametrize(
    ("raw", "expected"),
    (
        ("cm^-1", "cm⁻¹"),
        ("cm-1", "cm⁻¹"),
        ("cm^{-1}", "cm⁻¹"),
        ("cm**-1", "cm⁻¹"),
        ("cm⁻¹", "cm⁻¹"),
        ("Wavenumber (cm^-1)", "Wavenumber (cm⁻¹)"),
    ),
)
def test_display_unit_normalizes_wavenumber_notation(
    raw: str,
    expected: str,
) -> None:
    assert display_unit(raw) == expected
    assert format_display_units(f"峰位 992.524 {raw}") == f"峰位 992.524 {expected}"


def test_raman_answer_uses_superscript_unit_once_per_peak_group() -> None:
    samples = {
        "Urchin-VS4": [
            992.524,
            279.578,
            686.605,
            406.612,
            875.86,
            466.24,
        ],
        "Sea grass-VS4": [992.524, 282.17, 406.612, 684.013],
        "Octopus-VS4": [
            992.524,
            279.578,
            689.198,
            401.427,
            873.267,
            525.868,
        ],
        "Flower-VS4": [992.524, 279.578, 404.019, 694.383],
    }
    peak_analysis = []
    for series, positions in samples.items():
        peak_analysis.append({
            "series": series,
            "peaks": [
                {
                    "peak_position": position,
                    "peak_unit": "cm^-1",
                    "relative_intensity": 1.0 - index / 10.0,
                }
                for index, position in enumerate(positions)
            ],
        })
    data = {
        "n_curves": len(samples),
        "curves": [],
        "calibration": {"coordinate_space": "real", "x_axis_calibrated": True},
        "semantic_context": {
            "available": True,
            "technique": "Raman",
            "figure_kind": "raman_spectrum",
            "axis_unit": "cm^-1",
        },
        "peak_analysis": peak_analysis,
        "chart_analysis": {"chart_family": "Raman", "features": {"raman": []}},
    }
    evidence = [{
        "tool": "extract_curves",
        "result": {"status": "ok", "result": data},
    }]

    agent = MaterialsAgent.__new__(MaterialsAgent)
    answer = agent._image_evidence_answer(evidence)

    assert "Urchin-VS4：主峰 992.524 cm⁻¹；肩峰/次峰 " \
        "279.578、686.605、406.612、875.86、466.24 cm⁻¹。" in answer
    assert "Sea grass-VS4：主峰 992.524 cm⁻¹；肩峰/次峰 " \
        "282.17、406.612、684.013 cm⁻¹。" in answer
    assert "Octopus-VS4：主峰 992.524 cm⁻¹；肩峰/次峰 " \
        "279.578、689.198、401.427、873.267、525.868 cm⁻¹。" in answer
    assert "Flower-VS4：主峰 992.524 cm⁻¹；肩峰/次峰 " \
        "279.578、404.019、694.383 cm⁻¹。" in answer
    assert "cm^-1" not in answer

    # Presentation formatting must not rewrite the underlying tool contract.
    raw_peak = evidence[0]["result"]["result"]["peak_analysis"][0]["peaks"][0]
    assert raw_peak["peak_unit"] == "cm^-1"
    assert raw_peak["peak_position"] == 992.524
