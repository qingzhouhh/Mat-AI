"""Structural unit checks for structured evidence.

These checks verify that quantity/unit pairs are well formed.  Dimensional
conversion still belongs to the dedicated ``validate_units`` tool.
"""
from __future__ import annotations

import math
from typing import Any


def validate_evidence_units(value: Any, *, path: str = "$") -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    if isinstance(value, dict):
        if "unit" in value:
            unit = value.get("unit")
            quantity_key = "value" if "value" in value else "magnitude" if "magnitude" in value else None
            if not isinstance(unit, str) or not unit.strip():
                issues.append({
                    "path": f"{path}.unit",
                    "code": "empty_or_invalid_unit",
                    "message": "unit 字段必须是非空字符串",
                })
            if quantity_key is not None:
                quantity = value.get(quantity_key)
                if isinstance(quantity, (int, float)) and not isinstance(quantity, bool):
                    if not math.isfinite(float(quantity)):
                        issues.append({
                            "path": f"{path}.{quantity_key}",
                            "code": "non_finite_quantity",
                            "message": "quantity 必须是有限数值",
                        })
        units = value.get("units")
        if isinstance(units, dict):
            for key, unit in units.items():
                if not isinstance(unit, str) or not unit.strip():
                    issues.append({
                        "path": f"{path}.units.{key}",
                        "code": "empty_or_invalid_unit",
                        "message": "units 映射中的单位必须是非空字符串",
                    })
        for key, nested in value.items():
            issues.extend(validate_evidence_units(nested, path=f"{path}.{key}"))
    elif isinstance(value, (list, tuple)):
        for index, nested in enumerate(value):
            issues.extend(validate_evidence_units(nested, path=f"{path}[{index}]"))
    return issues
