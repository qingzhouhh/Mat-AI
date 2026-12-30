"""Deterministic unit normalization and physical-property comparability checks.

The helpers in this module never guess missing units and never treat a unit
conversion as evidence that two scientific measurements share the same
physical definition.  They only expose whether values can be converted to a
common unit and whether additional method/context review is still required.
"""
from __future__ import annotations

from collections.abc import Mapping
import math
import re
from typing import Any


SCHEMA_VERSION = "mat-ai/materials-data-unit-comparison/v1"

# alias_lower -> (canonical_unit, dimension, multiplicative factor to canonical)
_UNIT_DEFINITIONS: dict[str, tuple[str, str, float]] = {
    "ev": ("eV", "energy", 1.0),
    "mev": ("eV", "energy", 0.001),
    "ev/atom": ("eV/atom", "energy_per_atom", 1.0),
    "mev/atom": ("eV/atom", "energy_per_atom", 0.001),
    "gpa": ("GPa", "pressure", 1.0),
    "mpa": ("GPa", "pressure", 0.001),
    "pa": ("GPa", "pressure", 1.0e-9),
    "g/cm^3": ("g/cm^3", "density", 1.0),
    "g/cm3": ("g/cm^3", "density", 1.0),
    "g cm^-3": ("g/cm^3", "density", 1.0),
    "g*cm^-3": ("g/cm^3", "density", 1.0),
    "kg/m^3": ("g/cm^3", "density", 0.001),
    "kg/m3": ("g/cm^3", "density", 0.001),
    "a^3": ("A^3", "volume", 1.0),
    "angstrom^3": ("A^3", "volume", 1.0),
    "å^3": ("A^3", "volume", 1.0),
    "nm^3": ("A^3", "volume", 1000.0),
    "mu_b": ("mu_B", "magnetic_moment", 1.0),
    "μb": ("mu_B", "magnetic_moment", 1.0),
    "a*s/kg": ("A*s/kg", "specific_capacity", 1.0),
    "mah/g": ("A*s/kg", "specific_capacity", 3.6),
    "%": ("%", "percent", 1.0),
    "percent": ("%", "percent", 1.0),
    "count": ("count", "count", 1.0),
    "dimensionless": ("dimensionless", "dimensionless", 1.0),
}

_PROPERTY_ALIASES: dict[str, str] = {
    "band_gap": "band_gap",
    "bandgap": "band_gap",
    "band gap": "band_gap",
    "optical band gap": "band_gap",
    "optb88vdw_bandgap": "band_gap",
    "mbj_bandgap": "band_gap",
    "hse_gap": "band_gap",
    "formation_energy_per_atom": "formation_energy_per_atom",
    "formation_energy_peratom": "formation_energy_per_atom",
    "formation energy per atom": "formation_energy_per_atom",
    "formation energy": "formation_energy_per_atom",
    "energy_above_hull": "energy_above_hull",
    "energy above hull": "energy_above_hull",
    "ehull": "energy_above_hull",
    "e_hull": "energy_above_hull",
    "density": "density",
    "volume": "volume",
    "bulk_modulus_kv": "bulk_modulus",
    "bulk modulus": "bulk_modulus",
    "shear_modulus_gv": "shear_modulus",
    "shear modulus": "shear_modulus",
    "total_magnetization": "total_magnetization",
    "magmom_oszicar": "total_magnetization",
    "magnetization": "total_magnetization",
    "num_sites": "num_sites",
    "nat": "num_sites",
    "is_stable": "stability",
    "stability": "stability",
    "is_metal": "metallicity",
    "metallic": "metallicity",
}

_PROPERTY_DIMENSIONS: dict[str, str] = {
    "band_gap": "energy",
    "formation_energy_per_atom": "energy_per_atom",
    "energy_above_hull": "energy_per_atom",
    "density": "density",
    "volume": "volume",
    "bulk_modulus": "pressure",
    "shear_modulus": "pressure",
    "total_magnetization": "magnetic_moment",
    "num_sites": "count",
    "stability": "dimensionless",
    "metallicity": "dimensionless",
}


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def normalize_unit(unit: Any) -> dict[str, Any]:
    """Describe a source unit without inferring semantics for unknown units."""
    raw = str(unit or "").strip()
    key = re.sub(r"\s+", " ", raw).casefold()
    if raw.casefold() == "pending_review":
        return {
            "raw": raw,
            "canonical": None,
            "dimension": None,
            "factor_to_canonical": None,
            "recognized": False,
            "pending_review": True,
            "convertible": False,
        }
    definition = _UNIT_DEFINITIONS.get(key)
    if definition is None:
        return {
            "raw": raw,
            "canonical": None,
            "dimension": None,
            "factor_to_canonical": None,
            "recognized": False,
            "pending_review": False,
            "convertible": False,
        }
    canonical, dimension, factor = definition
    return {
        "raw": raw,
        "canonical": canonical,
        "dimension": dimension,
        "factor_to_canonical": factor,
        "recognized": True,
        "pending_review": False,
        "convertible": True,
    }


def convert_value(value: Any, source_unit: Any, target_unit: Any) -> dict[str, Any]:
    """Convert a finite numeric value when both units are known and compatible."""
    number = _finite_number(value)
    source = normalize_unit(source_unit)
    target = normalize_unit(target_unit)
    if number is None:
        return {
            "converted": False,
            "reason": "value_unavailable_or_non_numeric",
            "source": source,
            "target": target,
            "value": None,
        }
    if not source["recognized"] or not target["recognized"]:
        reason = (
            "unit_pending_review"
            if source["pending_review"] or target["pending_review"]
            else "unknown_or_missing_unit"
        )
        return {
            "converted": False,
            "reason": reason,
            "source": source,
            "target": target,
            "value": None,
        }
    if source["dimension"] != target["dimension"]:
        return {
            "converted": False,
            "reason": "dimension_mismatch",
            "source": source,
            "target": target,
            "value": None,
        }
    converted = number * float(source["factor_to_canonical"]) / float(
        target["factor_to_canonical"]
    )
    return {
        "converted": True,
        "reason": "compatible_units",
        "source": source,
        "target": target,
        "value": converted,
    }


def compare_quantities(
    left: Mapping[str, Any],
    right: Mapping[str, Any],
) -> dict[str, Any]:
    """Compare two numeric quantities in canonical units without semantic claims."""
    left_value = _finite_number(left.get("value"))
    right_value = _finite_number(right.get("value"))
    left_unit = normalize_unit(left.get("unit"))
    right_unit = normalize_unit(right.get("unit"))

    base = {
        "schema_version": SCHEMA_VERSION,
        "left": {
            "value": left_value,
            "unit": left_unit,
        },
        "right": {
            "value": right_value,
            "unit": right_unit,
        },
        "canonical_unit": None,
        "left_canonical_value": None,
        "right_canonical_value": None,
        "delta_right_minus_left": None,
    }
    if left_value is None or right_value is None:
        return {
            **base,
            "comparable": False,
            "status": "needs_review",
            "reason": "value_unavailable_or_non_numeric",
        }
    if left_unit["pending_review"] or right_unit["pending_review"]:
        return {
            **base,
            "comparable": False,
            "status": "needs_review",
            "reason": "unit_pending_review",
        }
    if not left_unit["recognized"] or not right_unit["recognized"]:
        return {
            **base,
            "comparable": False,
            "status": "needs_review",
            "reason": "unknown_or_missing_unit",
        }
    if left_unit["dimension"] != right_unit["dimension"]:
        return {
            **base,
            "comparable": False,
            "status": "needs_review",
            "reason": "dimension_mismatch",
        }

    left_canonical = left_value * float(left_unit["factor_to_canonical"])
    right_canonical = right_value * float(right_unit["factor_to_canonical"])
    return {
        **base,
        "canonical_unit": left_unit["canonical"],
        "left_canonical_value": left_canonical,
        "right_canonical_value": right_canonical,
        "delta_right_minus_left": right_canonical - left_canonical,
        "comparable": True,
        "status": "comparable",
        "reason": "compatible_units",
    }


def canonical_property_name(property_name: Any) -> str | None:
    """Map known source field names to a semantic property name."""
    raw = str(property_name or "").strip()
    key = re.sub(r"[\s\-]+", " ", raw).casefold()
    return _PROPERTY_ALIASES.get(raw.casefold()) or _PROPERTY_ALIASES.get(key)


def property_semantics(record: Mapping[str, Any]) -> dict[str, Any]:
    """Extract source property semantics and calculation method without guessing."""
    property_name = str(record.get("property") or "").strip()
    canonical = canonical_property_name(property_name)
    details = record.get("details") if isinstance(record.get("details"), Mapping) else {}
    method = str(
        record.get("calculation_method")
        or details.get("calculation_functional")
        or ""
    ).strip() or None
    source = str(record.get("source") or "").strip() or None
    experimental = bool(
        record.get("experimental_conditions")
        or source == "starrydata2"
        or method == "experimental_measurement"
    )
    unit = str(record.get("unit") or "").strip()
    expected_dimension = _PROPERTY_DIMENSIONS.get(canonical or "")
    normalized_unit = normalize_unit(unit)
    status = "ok"
    warnings: list[str] = []
    if canonical is None:
        status = "unknown_property_semantics"
        warnings.append("property_semantics_unknown")
    if normalized_unit["pending_review"]:
        status = "pending_review"
        warnings.append("unit_semantics_pending_review")
    elif expected_dimension and normalized_unit["recognized"]:
        if normalized_unit["dimension"] != expected_dimension:
            status = "unit_dimension_mismatch"
            warnings.append("unit_dimension_does_not_match_property_semantics")
    return {
        "source": source,
        "property": property_name or None,
        "canonical_property": canonical,
        "expected_dimension": expected_dimension,
        "unit": normalized_unit,
        "calculation_method": method or None,
        "calculation_or_experiment": "experimental" if experimental else "computed_or_unclassified",
        "status": status,
        "warnings": warnings,
    }


def assess_property_comparability(
    left: Mapping[str, Any],
    right: Mapping[str, Any],
) -> dict[str, Any]:
    """Check units, property meaning and method equivalence before a comparison."""
    left_semantics = property_semantics(left)
    right_semantics = property_semantics(right)
    quantity = compare_quantities(left, right)
    reasons: list[str] = []
    warnings: list[str] = []

    if left_semantics["canonical_property"] is None or right_semantics[
        "canonical_property"
    ] is None:
        reasons.append("property_semantics_unknown")
    elif left_semantics["canonical_property"] != right_semantics["canonical_property"]:
        reasons.append("property_semantics_mismatch")

    if not quantity["comparable"]:
        reasons.append(str(quantity["reason"]))

    if any(
        item["status"] == "pending_review"
        for item in (left_semantics, right_semantics)
    ):
        reasons.append("unit_or_property_semantics_pending_review")

    left_kind = left_semantics["calculation_or_experiment"]
    right_kind = right_semantics["calculation_or_experiment"]
    if left_kind != right_kind and "experimental" in {left_kind, right_kind}:
        reasons.append("computed_and_experimental_are_not_interchangeable")
        warnings.append("experimental_vs_computed_requires_explicit_context")
        method_equivalent = False
    else:
        left_method = str(left_semantics.get("calculation_method") or "").casefold()
        right_method = str(right_semantics.get("calculation_method") or "").casefold()
        if left_method and right_method and left_method == right_method:
            method_equivalent = True
        elif left_method and right_method and left_method != right_method:
            method_equivalent = False
            reasons.append("calculation_methods_differ")
        else:
            method_equivalent = False
            reasons.append("calculation_method_not_verified_equivalent")
            warnings.append("missing_calculation_method_prevents_equivalence_claim")

    unique_reasons = list(dict.fromkeys(reasons))
    status = "comparable" if not unique_reasons else (
        "incompatible"
        if "property_semantics_mismatch" in unique_reasons
        else "needs_review"
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "status": status,
        "comparable": status == "comparable",
        "reasons": unique_reasons,
        "warnings": list(dict.fromkeys(warnings)),
        "quantity_comparison": quantity,
        "left_semantics": left_semantics,
        "right_semantics": right_semantics,
        "method_equivalent": method_equivalent,
    }


__all__ = [
    "SCHEMA_VERSION",
    "assess_property_comparability",
    "canonical_property_name",
    "compare_quantities",
    "convert_value",
    "normalize_unit",
    "property_semantics",
]
