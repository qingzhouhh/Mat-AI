from __future__ import annotations

import pytest

from mcp_servers.materials_calc import validate_units


def test_validate_units_accepts_documented_energy_dimension() -> None:
    response = validate_units(
        value=1.0,
        unit="eV",
        expected_dimension="energy",
        target_unit="J",
    )
    result = response["result"]
    assert result["valid"] is True
    assert result["converted_value"] == pytest.approx(1.602176634e-19)
    assert result["converted_unit"] == "J"
    assert result["input_dimension"] == result["expected_dimension"]


def test_validate_units_accepts_specific_capacity_dimension_alias() -> None:
    response = validate_units(
        value=350.0,
        unit="mAh/g",
        expected_dimension="specific-capacity",
    )
    assert response["result"]["valid"] is True


def test_validate_units_keeps_concrete_unit_expression_contract() -> None:
    response = validate_units(
        value=1.0,
        unit="eV",
        expected_dimension="J",
    )
    assert response["result"]["valid"] is True


def test_validate_units_reports_dimension_mismatch_without_raising() -> None:
    response = validate_units(
        value=1.0,
        unit="eV",
        expected_dimension="length",
    )
    assert response["result"]["valid"] is False
    assert "单位维度与字段契约不一致" in response["caveat"]


def test_validate_units_reports_unknown_dimension_as_structured_error() -> None:
    response = validate_units(
        value=1.0,
        unit="eV",
        expected_dimension="not_a_real_dimension",
    )
    assert response["result"]["valid"] is False
    assert "UndefinedUnitError" in response["result"]["error"]
