from __future__ import annotations

from mcp_servers.structure import (
    check_composition_feasibility,
    normalize_formula,
    parse_composition,
    resolve_material,
)
from agent.tool_contracts import normalize_tool_result


def test_material_resolver_normalizes_formula_case() -> None:
    assert normalize_formula("NaCL") == "NaCl"
    assert normalize_formula("LI2O3") == "Li2O3"
    assert (
        normalize_formula("LiMn0.5Fe0.375Mg0.125BO3")
        == "LiMn0.5Fe0.375Mg0.125BO3"
    )
    assert parse_composition("NaCL")["molar_mass_g_mol"] == 58.44
    assert (
        parse_composition("LiMn0.5Fe0.375Mg0.125BO3")["formula"]
        == "LiMn0.5Fe0.375Mg0.125BO3"
    )


def test_material_resolver_returns_composition_and_exact_candidates() -> None:
    result = resolve_material("氯化钠")
    assert result["status"] == "ok"
    assert result["canonical_formula"] == "NaCl"
    assert result["composition"]["molar_mass_g_mol"] == 58.44
    assert result["charge_check"]["charge_neutral"] is True
    assert result["phase_candidates"]
    assert "晶体结构" in result["phase_candidates"][0]["title"]


def test_material_resolver_flags_nonneutral_composition() -> None:
    result = resolve_material("Li2O3")
    assert result["canonical_formula"] == "Li2O3"
    assert result["charge_check"]["charge_neutral"] is False
    assert result["resolution"] == "composition_only"


def test_smact_accepts_charge_neutral_compositions() -> None:
    nacl = check_composition_feasibility("NaCl")
    assert nacl["status"] == "ok"
    assert nacl["feasible"] is True
    assert nacl["screen_result"] == "pass"
    assert nacl["formula"] == "NaCl"
    assert {
        "Na": 1,
        "Cl": -1,
    } in [
        item["oxidation_states"]
        for item in nacl["candidate_oxidation_states"]
    ]
    assert nacl["source"].startswith("smact:")
    assert "+pymatgen:" in nacl["source"]

    doped = check_composition_feasibility(
        "LiMn0.5Fe0.375Mg0.125BO3"
    )
    assert doped["feasible"] is True
    assert doped["integer_ratio"] == {
        "Li": 8,
        "Mn": 4,
        "Fe": 3,
        "Mg": 1,
        "B": 8,
        "O": 24,
    }


def test_smact_separates_complete_counts_from_returned_candidates() -> None:
    result = check_composition_feasibility(
        "LiFePO4",
        oxidation_states_set="icsd24",
        max_solutions=5,
    )
    assert result["feasible"] is True
    assert result["solution_counts"] == {
        "primary": 10,
        "conservative_pymatgen_sp": 4,
        "broad_icsd24": 10,
    }
    assert result["returned_candidate_count"] == 5
    assert len(result["candidate_oxidation_states"]) == 5
    assert result["candidate_counts"] == {
        "conservative_pymatgen_sp": 4,
        "primary_extra": 1,
        "broad_icsd24_fallback": 0,
        "total": 5,
    }
    assert [
        item["oxidation_states_source"]
        for item in result["candidate_oxidation_states"]
    ] == [
        "pymatgen_sp",
        "pymatgen_sp",
        "pymatgen_sp",
        "pymatgen_sp",
        "icsd24",
    ]

    limited = check_composition_feasibility(
        "LiFePO4",
        oxidation_states_set="icsd24",
        max_solutions=1,
    )
    assert limited["feasible"] is True
    assert limited["solution_counts"]["primary"] == 10
    assert limited["returned_candidate_count"] == 1
    assert limited["candidate_oxidation_states"][0][
        "oxidation_states_source"
    ] == "pymatgen_sp"


def test_smact_complex_stoichiometry_keeps_precise_counts() -> None:
    result = check_composition_feasibility(
        "LiMn0.5Fe0.375Mg0.125BO3",
        oxidation_states_set="icsd24",
        max_solutions=8,
    )
    assert result["feasible"] is True
    assert result["solution_counts"] == {
        "primary": 11,
        "conservative_pymatgen_sp": 1,
        "broad_icsd24": 11,
    }
    assert result["returned_candidate_count"] == 8
    assert result["candidate_counts"]["conservative_pymatgen_sp"] == 1
    assert result["candidate_oxidation_states"][0][
        "oxidation_states_source"
    ] == "pymatgen_sp"


def test_smact_marks_low_trust_wiki_candidates_for_review() -> None:
    result = check_composition_feasibility(
        "LiFePO4",
        oxidation_states_set="wiki",
        max_solutions=8,
    )
    assert result["feasible"] is True
    assert result["oxidation_states_set_quality"] == "low_trust"
    assert result["solution_counts"]["primary"] == 34
    assert result["solution_counts"]["conservative_pymatgen_sp"] == 4
    assert result["returned_candidate_count"] == 8
    assert result["review_required"] is True
    assert "low_trust_oxidation_states_set" in result["review_reasons"]
    assert "Wikipedia" in result["caveat"]
    assert all(
        item["oxidation_states_source"] in {"pymatgen_sp", "wiki"}
        for item in result["candidate_oxidation_states"]
    )


def test_smact_broad_fallback_is_explicitly_nonconclusive() -> None:
    result = check_composition_feasibility(
        "MgB2",
        oxidation_states_set="pymatgen_sp",
        max_solutions=8,
    )
    assert result["feasible"] is None
    assert result["screen_result"] == "depends_on_oxidation_states_set"
    assert result["solution_counts"] == {
        "primary": 0,
        "conservative_pymatgen_sp": 0,
        "broad_icsd24": 1,
    }
    assert result["returned_candidate_count"] == 1
    assert result["candidate_counts"]["broad_icsd24_fallback"] == 1
    assert result["candidate_oxidation_states"][0][
        "oxidation_states_source"
    ] == "icsd24"
    assert result["review_required"] is True
    assert "仅在回退到 icsd24" in result["caveat"]


def test_smact_rejects_nonneutral_rule_violation() -> None:
    result = check_composition_feasibility("Li2O3")
    assert result["status"] == "ok"
    assert result["feasible"] is False
    assert result["screen_result"] == "no_charge_neutral_rule_solution"
    assert "不代表热力学稳定" in result["caveat"]


def test_smact_marks_mixed_valence_alloy_and_single_element_cases() -> None:
    cobalt_oxide = check_composition_feasibility("Co3O4")
    assert cobalt_oxide["feasible"] is None
    assert cobalt_oxide["screen_result"] == "mixed_valence_required"

    alloy = check_composition_feasibility("FeNi")
    assert alloy["feasible"] is None
    assert alloy["screen_result"] == "not_applicable_alloy_or_intermetallic"

    silicon = check_composition_feasibility("Si")
    assert silicon["feasible"] is None
    assert silicon["screen_result"] == "not_applicable_single_element"


def test_smact_handles_invalid_inputs_and_wraps_envelope() -> None:
    unknown = check_composition_feasibility("Xx2")
    assert unknown["status"] == "error"
    assert unknown["error"] == "unsupported_element"

    invalid_set = check_composition_feasibility(
        "NaCl",
        oxidation_states_set="not-a-real-set",
    )
    assert invalid_set["status"] == "error"
    assert invalid_set["error"] == "invalid_oxidation_states_set"

    envelope = normalize_tool_result(
        "check_composition_feasibility",
        check_composition_feasibility("NaCl"),
    )
    assert envelope.tool == "check_composition_feasibility"
    assert envelope.status == "ok"
    assert envelope.result["feasible"] is True
