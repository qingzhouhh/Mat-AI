"""Source-scoped material candidate alignment across audited datasets.

Chemical-formula equality is evidence, not identity.  This module keeps every
source entry separate, compares optional structural evidence, and only forms a
cross-source candidate entity when the rule-based evidence is sufficient.
Scores are deterministic evidence weights, not probabilities.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
import hashlib
import json
import math
import re
from typing import Any

try:  # pymatgen is already a project dependency; keep a CLI-safe fallback.
    from pymatgen.core import Composition
except Exception:  # pragma: no cover - exercised only in minimal environments
    Composition = None  # type: ignore[assignment,misc]


SCHEMA_VERSION = "mat-ai/material-entity-alignment/v1"
MATCH_SCORE_KIND = "deterministic_rule_score_not_probability"
_SIMPLE_FORMULA_TOKEN = re.compile(r"([A-Z][a-z]?)(\d+(?:\.\d+)?)?")
_SIMPLE_FORMULA_FULL = re.compile(r"(?:[A-Z][a-z]?\d*(?:\.\d+)?)+")


def _finite(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _fallback_composition(token: str) -> dict[str, float] | None:
    if not token or _SIMPLE_FORMULA_FULL.fullmatch(token) is None:
        return None
    counts: dict[str, float] = {}
    consumed = "".join(match.group(0) for match in _SIMPLE_FORMULA_TOKEN.finditer(token))
    if consumed != token:
        return None
    for match in _SIMPLE_FORMULA_TOKEN.finditer(token):
        element = match.group(1)
        amount = float(match.group(2) or 1.0)
        if amount <= 0:
            return None
        counts[element] = counts.get(element, 0.0) + amount
    return counts or None


def _reduced_counts(counts: Mapping[str, float]) -> dict[str, float]:
    if not counts:
        return {}
    smallest = min(float(value) for value in counts.values() if float(value) > 0)
    if smallest <= 0:
        return {key: float(value) for key, value in counts.items()}
    reduced = {key: float(value) / smallest for key, value in counts.items()}
    # Normalize near-integers so Fe2O3 and Fe4O6 share one canonical form.
    normalized: dict[str, float] = {}
    for key, value in reduced.items():
        rounded = round(value)
        normalized[key] = float(rounded) if abs(value - rounded) < 1e-7 else round(value, 10)
    return normalized


def normalize_formula_identity(formula: Any) -> dict[str, Any]:
    """Normalize a stoichiometric formula for candidate comparison only."""
    raw = str(formula or "").strip()
    token = re.sub(r"\s+", "", raw)
    if not token:
        return {
            "status": "missing",
            "raw": raw,
            "valid": False,
            "reason": "formula_missing",
        }
    if any(marker in token for marker in ("|", ":", ";", "/")):
        return {
            "status": "not_stoichiometric_formula",
            "raw": raw,
            "valid": False,
            "reason": "contains_non_stoichiometric_separator",
        }
    if re.fullmatch(r"[A-Z]{3,}", token):
        return {
            "status": "ambiguous_acronym",
            "raw": raw,
            "valid": False,
            "reason": "all_uppercase_acronym_requires_explicit_formula_or_alias",
        }

    counts: dict[str, float] | None = None
    parser = "local_formula_parser"
    if Composition is not None:
        try:
            composition = Composition(token)
            raw_counts = {
                str(element.symbol): float(amount)
                for element, amount in composition.get_el_amt_dict().items()
            }
            counts = _reduced_counts(raw_counts)
            parser = "pymatgen_composition"
        except Exception:
            counts = None
    if counts is None:
        fallback = _fallback_composition(token)
        if fallback is not None:
            counts = _reduced_counts(fallback)
    if not counts:
        return {
            "status": "unparseable",
            "raw": raw,
            "valid": False,
            "reason": "formula_could_not_be_parsed",
            "parser": parser,
        }

    total = sum(counts.values())
    elements = sorted(counts)
    canonical_formula = "".join(
        f"{element}{'' if abs(counts[element] - 1.0) < 1e-9 else f'{counts[element]:g}'}"
        for element in elements
    )
    return {
        "status": "ok",
        "raw": raw,
        "valid": True,
        "canonical_formula": canonical_formula,
        "reduced_counts": {element: counts[element] for element in elements},
        "fractions": {
            element: round(counts[element] / total, 10)
            for element in elements
        },
        "elements": elements,
        "chemical_system": "-".join(elements),
        "parser": parser,
    }


def _as_list_of_three(value: Any) -> list[float] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        return None
    numbers = [_finite(item) for item in value]
    if any(item is None for item in numbers):
        return None
    return [float(item) for item in numbers if item is not None]


def _normalize_lattice(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, Mapping):
        return None
    abc = _as_list_of_three(raw.get("abc"))
    angles = _as_list_of_three(raw.get("angles"))
    parameters = raw.get("lattice_parameters")
    if isinstance(parameters, Mapping):
        abc = abc or _as_list_of_three(parameters.get("abc"))
        angles = angles or _as_list_of_three(parameters.get("angles"))
    lattice = raw.get("lattice")
    if isinstance(lattice, Mapping):
        abc = abc or _as_list_of_three([lattice.get("a"), lattice.get("b"), lattice.get("c")])
        angles = angles or _as_list_of_three([
            lattice.get("alpha"),
            lattice.get("beta"),
            lattice.get("gamma"),
        ])
    if abc is None and angles is None:
        return None
    return {"abc": abc, "angles": angles, "unit": "angstrom_degree"}


def _normalize_symmetry_symbol(value: Any) -> str | None:
    text = str(value or "").strip().casefold()
    if not text:
        return None
    return re.sub(r"[^a-z0-9]", "", text) or None


def _normalize_space_group_number(value: Any) -> str | None:
    text = str(value or "").strip()
    if not text:
        return None
    if re.fullmatch(r"\d+\.0+", text):
        text = text.split(".", 1)[0]
    return text


def _identity_block(record: Mapping[str, Any]) -> dict[str, Any]:
    details = record.get("details") if isinstance(record.get("details"), Mapping) else {}
    for key in ("identity_resolution", "identity"):
        candidate = details.get(key)
        if isinstance(candidate, Mapping):
            return dict(candidate)
    return {}


def candidate_from_source_record(record: Mapping[str, Any]) -> dict[str, Any]:
    """Create one source-scoped candidate without merging any other record."""
    details = record.get("details") if isinstance(record.get("details"), Mapping) else {}
    identity = _identity_block(record)
    source = str(record.get("source") or identity.get("source") or "").strip()
    material_id = str(record.get("material_id") or identity.get("material_id") or "").strip()
    sample_details = details.get("sample") if isinstance(details.get("sample"), Mapping) else {}
    source_row = details.get("source_row") if isinstance(details.get("source_row"), Mapping) else {}
    formula = (
        details.get("formula")
        or details.get("composition")
        or identity.get("formula")
        or sample_details.get("formula")
        or source_row.get("composition")
    )
    formula_identity = normalize_formula_identity(formula)
    chemical_system = identity.get("chemical_system") or details.get("chemical_system")
    if not chemical_system and formula_identity.get("valid"):
        chemical_system = formula_identity.get("chemical_system")

    space_group_symbol = (
        identity.get("space_group_symbol")
        or identity.get("space_group")
        or details.get("space_group_symbol")
        or details.get("space_group")
    )
    space_group_number = (
        identity.get("space_group_number")
        or details.get("space_group_number")
    )
    crystal_system = identity.get("crystal_system") or details.get("crystal_system")
    lattice = _normalize_lattice(identity)
    if lattice is None:
        lattice = _normalize_lattice(details.get("lattice_parameters"))
    if lattice is None:
        lattice = _normalize_lattice(record.get("structure"))
    reference = identity.get("reference") or details.get("reference")
    warnings = list(dict.fromkeys(str(item) for item in record.get("warnings") or []))
    identity_scope = (
        "paper_sample"
        if source == "starrydata2"
        or "material_identity_is_paper_sample_scoped" in warnings
        else "source_material_entry"
    )
    source_identity = f"{source}:{material_id}" if source and material_id else f"{source or 'unknown'}"
    return {
        "schema_version": "mat-ai/material-entity-candidate/v1",
        "candidate_id": source_identity,
        "source_identity": source_identity,
        "source": source or None,
        "material_id": material_id or None,
        "identity_scope": identity_scope,
        "formula": str(formula) if formula is not None else None,
        "formula_identity": formula_identity,
        "chemical_system": str(chemical_system) if chemical_system else None,
        "crystal_system": str(crystal_system).casefold() if crystal_system else None,
        "space_group_symbol": _normalize_symmetry_symbol(space_group_symbol),
        "space_group_number": _normalize_space_group_number(space_group_number),
        "lattice": lattice,
        "source_reference": str(reference) if reference else None,
        "trace_ids": [str(record.get("trace_id"))] if record.get("trace_id") else [],
        "warnings": warnings,
    }


def _lattice_comparison(
    left: Mapping[str, Any] | None,
    right: Mapping[str, Any] | None,
) -> dict[str, Any]:
    if not isinstance(left, Mapping) or not isinstance(right, Mapping):
        return {"state": "unavailable", "max_relative_difference": None}
    differences: list[float] = []
    left_abc = _as_list_of_three(left.get("abc"))
    right_abc = _as_list_of_three(right.get("abc"))
    if left_abc and right_abc:
        for first, second in zip(left_abc, right_abc, strict=True):
            denominator = max(abs(first), abs(second), 1e-9)
            differences.append(abs(first - second) / denominator)
    left_angles = _as_list_of_three(left.get("angles"))
    right_angles = _as_list_of_three(right.get("angles"))
    if left_angles and right_angles:
        for first, second in zip(left_angles, right_angles, strict=True):
            differences.append(abs(first - second) / 90.0)
    if not differences:
        return {"state": "unavailable", "max_relative_difference": None}
    maximum = max(differences)
    if maximum <= 0.05:
        state = "compatible_within_5_percent"
    elif maximum <= 0.10:
        state = "near_within_10_percent"
    else:
        state = "mismatch"
    return {
        "state": state,
        "max_relative_difference": round(maximum, 6),
    }


def _space_group_compatible(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool | None:
    left_symbol = left.get("space_group_symbol")
    right_symbol = right.get("space_group_symbol")
    if left_symbol and right_symbol:
        return left_symbol == right_symbol
    left_number = left.get("space_group_number")
    right_number = right.get("space_group_number")
    if left_number and right_number:
        return left_number == right_number
    return None


def _canonical_candidate(value: Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(value.get("candidate_id"), str) and "formula_identity" in value:
        return dict(value)
    return candidate_from_source_record(value)


def assess_candidate_pair(
    left: Mapping[str, Any],
    right: Mapping[str, Any],
) -> dict[str, Any]:
    """Assess a possible cross-source identity link using traceable evidence."""
    left_candidate = _canonical_candidate(left)
    right_candidate = _canonical_candidate(right)
    left_id = str(left_candidate.get("candidate_id") or "")
    right_id = str(right_candidate.get("candidate_id") or "")
    base = {
        "left_candidate_id": left_id,
        "right_candidate_id": right_id,
        "left_source": left_candidate.get("source"),
        "right_source": right_candidate.get("source"),
        "score_kind": MATCH_SCORE_KIND,
        "evidence": {},
        "reasons": [],
        "warnings": [],
        "match_score": 0.0,
    }
    if left_id == right_id:
        return {
            **base,
            "status": "matched",
            "match_score": 1.0,
            "reasons": ["same_source_record"],
        }
    if left_candidate.get("identity_scope") == "paper_sample" or right_candidate.get(
        "identity_scope"
    ) == "paper_sample":
        return {
            **base,
            "status": "needs_review",
            "reasons": ["paper_sample_identity_is_not_a_stoichiometric_material_entity"],
            "warnings": [
                "starrydata2_composition_is_a_source_token_not_a_stoichiometric_formula",
                "paper_sample_identity_requires_manual_crosswalk",
            ],
        }
    if left_candidate.get("source") == right_candidate.get("source"):
        return {
            **base,
            "status": "needs_review",
            "reasons": ["same_source_distinct_ids_are_not_automatically_merged"],
        }

    left_formula = left_candidate.get("formula_identity") or {}
    right_formula = right_candidate.get("formula_identity") or {}
    if not left_formula.get("valid") or not right_formula.get("valid"):
        return {
            **base,
            "status": "needs_review",
            "reasons": ["formula_identity_unavailable_or_unparseable"],
        }
    if left_formula.get("canonical_formula") != right_formula.get("canonical_formula"):
        return {
            **base,
            "status": "incompatible",
            "reasons": ["normalized_formula_mismatch"],
            "evidence": {
                "left_formula": left_formula.get("canonical_formula"),
                "right_formula": right_formula.get("canonical_formula"),
            },
        }

    space_group_equal = _space_group_compatible(left_candidate, right_candidate)
    left_crystal = left_candidate.get("crystal_system")
    right_crystal = right_candidate.get("crystal_system")
    crystal_equal = (
        left_crystal == right_crystal
        if left_crystal and right_crystal
        else None
    )
    lattice = _lattice_comparison(left_candidate.get("lattice"), right_candidate.get("lattice"))
    lattice_state = str(lattice.get("state") or "unavailable")
    lattice_compatible = lattice_state in {
        "compatible_within_5_percent",
        "near_within_10_percent",
    }
    reference = None
    if left_candidate.get("source") == "jarvis" and right_candidate.get("source") == "materials_project":
        reference = left_candidate.get("source_reference")
        reference_matches = bool(reference and reference == right_candidate.get("material_id"))
    elif right_candidate.get("source") == "jarvis" and left_candidate.get("source") == "materials_project":
        reference = right_candidate.get("source_reference")
        reference_matches = bool(reference and reference == left_candidate.get("material_id"))
    else:
        reference_matches = False

    score = 0.35  # Equal normalized formula is necessary but insufficient.
    if reference_matches:
        score += 0.20
    if space_group_equal is True:
        score += 0.20
    if lattice_compatible:
        score += 0.15
    if crystal_equal is True:
        score += 0.10
    score = round(min(score, 1.0), 4)
    reasons = ["normalized_formula_equal"]
    warnings: list[str] = []
    if reference_matches:
        reasons.append("jarvis_reference_matches_materials_project_id")
        warnings.append("cross_source_reference_is_evidence_not_automatic_merge")
    if space_group_equal is True:
        reasons.append("space_group_equal")
    elif space_group_equal is False:
        reasons.append("space_group_differs")
    else:
        reasons.append("space_group_unavailable")
    if lattice_compatible:
        reasons.append("lattice_parameters_compatible")
    elif lattice_state == "mismatch":
        reasons.append("lattice_parameters_differ")
        warnings.append("same_formula_but_lattice_mismatch_may_be_distinct_polymorph_or_setting")
    else:
        reasons.append("lattice_parameters_unavailable")
    if crystal_equal is True:
        reasons.append("crystal_system_equal")
    elif crystal_equal is False:
        reasons.append("crystal_system_differs")

    structural_conflict = space_group_equal is False or crystal_equal is False or lattice_state == "mismatch"
    matched = False
    if not structural_conflict:
        if space_group_equal is True and lattice_compatible:
            matched = True
        elif reference_matches and (space_group_equal is True or lattice_compatible):
            matched = True
    if matched:
        status = "matched"
        reasons.append("multiple_independent_identity_evidence")
    elif structural_conflict:
        status = "needs_review"
        reasons.append("same_formula_but_structural_identity_requires_review")
    else:
        status = "candidate"
        warnings.append("formula_match_alone_does_not_establish_same_material_entity")

    return {
        **base,
        "status": status,
        "match_score": score,
        "reasons": list(dict.fromkeys(reasons)),
        "warnings": list(dict.fromkeys(warnings)),
        "evidence": {
            "left_formula": left_formula.get("canonical_formula"),
            "right_formula": right_formula.get("canonical_formula"),
            "space_group_equal": space_group_equal,
            "crystal_system_equal": crystal_equal,
            "lattice_comparison": lattice,
            "source_reference_matches": reference_matches,
        },
    }


def _cluster_id(source_identities: Iterable[str]) -> str:
    payload = json.dumps(sorted(source_identities), ensure_ascii=False).encode("utf-8")
    return "entity-" + hashlib.sha256(payload).hexdigest()[:16]


def align_material_candidates(records: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Align source-scoped records without forcing same-formula candidates together."""
    by_identity: dict[str, dict[str, Any]] = {}
    for record in records:
        candidate = _canonical_candidate(record)
        identity = str(candidate.get("candidate_id") or "")
        if not identity:
            continue
        existing = by_identity.get(identity)
        if existing is None:
            by_identity[identity] = candidate
            continue
        existing["warnings"] = list(dict.fromkeys([
            *existing.get("warnings", []),
            *candidate.get("warnings", []),
        ]))
        existing["trace_ids"] = list(dict.fromkeys([
            *existing.get("trace_ids", []),
            *candidate.get("trace_ids", []),
        ]))

    candidates = sorted(
        by_identity.values(),
        key=lambda item: str(item.get("candidate_id") or ""),
    )
    pair_assessments: list[dict[str, Any]] = []
    for index, left in enumerate(candidates):
        for right in candidates[index + 1:]:
            if left.get("source") == right.get("source"):
                continue
            pair_assessments.append(assess_candidate_pair(left, right))

    parent = {str(item["candidate_id"]): str(item["candidate_id"]) for item in candidates}
    members: dict[str, set[str]] = {key: {key} for key in parent}

    def find(key: str) -> str:
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    rejected_links: list[dict[str, Any]] = []
    matched_pairs = sorted(
        (item for item in pair_assessments if item.get("status") == "matched"),
        key=lambda item: (-float(item.get("match_score") or 0.0), str(item.get("left_candidate_id"))),
    )
    for item in matched_pairs:
        left_id = str(item["left_candidate_id"])
        right_id = str(item["right_candidate_id"])
        left_root = find(left_id)
        right_root = find(right_id)
        if left_root == right_root:
            continue
        left_sources = {
            by_identity[member].get("source")
            for member in members[left_root]
        }
        right_sources = {
            by_identity[member].get("source")
            for member in members[right_root]
        }
        if left_sources & right_sources:
            rejected_links.append({
                "left_candidate_id": left_id,
                "right_candidate_id": right_id,
                "reason": "ambiguous_multiple_same_source_candidates",
            })
            continue
        parent[right_root] = left_root
        members[left_root].update(members.pop(right_root))

    possible_links: dict[str, list[dict[str, Any]]] = {}
    for item in pair_assessments:
        if item.get("status") == "matched":
            continue
        for key in (str(item["left_candidate_id"]), str(item["right_candidate_id"])):
            possible_links.setdefault(key, []).append(item)

    clusters: list[dict[str, Any]] = []
    for root, member_ids in sorted(members.items()):
        ordered_members = sorted(member_ids)
        source_entries = [by_identity[key] for key in ordered_members]
        cluster_status = "matched_entity_candidate" if len(ordered_members) > 1 else "single_source_candidate"
        clusters.append({
            "cluster_id": _cluster_id(ordered_members),
            "identity_status": cluster_status,
            "member_count": len(ordered_members),
            "member_candidate_ids": ordered_members,
            "sources": sorted({
                str(item.get("source"))
                for item in source_entries
                if item.get("source")
            }),
            "canonical_formulas": sorted({
                str((item.get("formula_identity") or {}).get("canonical_formula"))
                for item in source_entries
                if (item.get("formula_identity") or {}).get("canonical_formula")
            }),
        })

    unresolved = any(
        item.get("status") in {"candidate", "needs_review"}
        and (
            (item.get("evidence") or {}).get("left_formula")
            == (item.get("evidence") or {}).get("right_formula")
            or item.get("status") == "needs_review"
        )
        for item in pair_assessments
    )
    status = "needs_review" if unresolved or rejected_links else "ok"
    return {
        "schema_version": SCHEMA_VERSION,
        "status": status,
        "score_kind": MATCH_SCORE_KIND,
        "candidate_count": len(candidates),
        "cluster_count": len(clusters),
        "candidates": candidates,
        "clusters": clusters,
        "pair_assessments": pair_assessments,
        "rejected_links": rejected_links,
        "boundary": (
            "同一来源的不同 ID 永不自动合并；跨来源匹配分数是规则证据强度，"
            "不是概率，也不能替代人工实体审核。"
        ),
    }


__all__ = [
    "MATCH_SCORE_KIND",
    "SCHEMA_VERSION",
    "align_material_candidates",
    "assess_candidate_pair",
    "candidate_from_source_record",
    "normalize_formula_identity",
]
