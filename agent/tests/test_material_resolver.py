from __future__ import annotations

from mcp_servers.structure import (
    check_composition_feasibility,
    find_material_alias,
    is_ambiguous_uppercase_acronym,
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


def test_parse_composition_rejects_non_formula_characters_and_trailing_tokens() -> None:
    for value in ("LiFePO4@", "LiFePO4#", "LiFePO4??", "Li2.", "@LiFePO4"):
        result = parse_composition(value)
        assert result["status"] == "error", value
        assert result["error"] == "invalid_formula", value
        assert "formula" in result

    assert parse_composition(" LiFePO4 ")["formula"] == "LiFePO4"
    assert parse_composition("NaCL")["formula"] == "NaCl"


def test_parse_composition_rejects_empty_and_unknown_formulas() -> None:
    assert parse_composition("")["error"] == "empty_formula"
    unknown = parse_composition("Zz2O3")
    assert unknown["status"] == "error"
    assert unknown["error"] == "invalid_formula"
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


def test_composition_only_resolution_is_successful_for_exact_formula() -> None:
    result = resolve_material("YAg")

    assert result["status"] == "ok"
    assert result["resolution"] == "composition_only"
    assert result["composition"]["molar_mass_g_mol"] > 0
    assert result["phase_candidates"] == []


def test_bare_uppercase_acronym_is_not_partitioned_as_formula() -> None:
    assert is_ambiguous_uppercase_acronym("YAG")
    assert is_ambiguous_uppercase_acronym("YSZ")
    assert normalize_formula("YAG") is None
    assert parse_composition("YAG")["error"] == "ambiguous_uppercase_acronym"

    # YAg is an explicitly cased formula candidate and must not silently
    # become the YAG material abbreviation.
    assert normalize_formula("YAg") == "YAg"
    assert find_material_alias("YAg") is None
    result = resolve_material("YAg")
    assert result["canonical_formula"] == "YAg"
    assert result["phase_candidates"] == []
    assert result["literature_candidates"] == []


def test_controlled_alias_keeps_literature_separate_from_phase_evidence() -> None:
    assert find_material_alias("YAG材料是什么") == ("YAG", "Y3Al5O12")
    result = resolve_material("YAG")
    assert result["status"] == "ok"
    assert result["matched_alias"] == "YAG"
    assert result["canonical_formula"] == "Y3Al5O12"
    assert result["resolution"] == "alias_composition_only"
    assert result["phase_candidates"] == []
    assert "钇铝石榴石" in result["common_names"]
    assert all(
        item.get("match_type") == "exact_case_sensitive_formula_token"
        for item in result["literature_candidates"]
    )
    assert all(
        item.get("title") != "s clear that"
        for item in result["literature_candidates"]
    )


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
