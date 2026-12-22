from __future__ import annotations

from agent.core import MaterialsAgent


def test_lowercase_or_uppercase_formula_is_normalized() -> None:
    assert MaterialsAgent._formula_from_question(
        "LI2O3是什么材料"
    ) == "Li2O3"
    assert MaterialsAgent._formula_from_question(
        "LiCoO2 的摩尔质量是多少"
    ) == "LiCoO2"
    assert MaterialsAgent._formula_from_question(
        "NaCL的化学式是什么"
    ) == "NaCl"
    assert MaterialsAgent._formula_from_question(
        "NaCl是什么"
    ) == "NaCl"
    assert MaterialsAgent._formula_from_question(
        "什么是LiCoO2"
    ) == "LiCoO2"
    assert MaterialsAgent._formula_from_question(
        "LiFePO4 的电荷中性吗"
    ) == "LiFePO4"
    assert MaterialsAgent._formula_from_question(
        "LiMn0.5Fe0.375Mg0.125BO3 的电荷中性吗"
    ) == "LiMn0.5Fe0.375Mg0.125BO3"
    assert MaterialsAgent._formula_from_question(
        "Co0.5Ni0.5O 的价态是否合理"
    ) == "Co0.5Ni0.5O"


def test_formula_answer_uses_composition_and_charge_plausibility() -> None:
    agent = MaterialsAgent.__new__(MaterialsAgent)
    evidence = [{
        "tool": "parse_composition",
        "result": {
            "result": {
                "formula": "Li2O3",
                "molar_mass_g_mol": 61.877,
                "atom_counts": {"Li": 2, "O": 3},
                "atom_fractions": {"Li": 0.4, "O": 0.6},
            }
        },
    }, {
        "tool": "search_literature",
        "result": {"result": {"results": []}},
    }]
    answer = agent._formula_evidence_answer("Li2O3", evidence)
    assert "61.877 g/mol" in answer
    assert "总电荷为 -4" in answer
    assert "未检索到 Li2O3" in answer


def test_smact_answer_prefers_conservative_candidate_and_reports_counts() -> None:
    line = MaterialsAgent._composition_feasibility_answer_line([{
        "tool": "check_composition_feasibility",
        "result": {
            "status": "ok",
            "result": {
                "feasible": True,
                "screen_result": "pass",
                "oxidation_states_set_quality": "broad_screened",
                "solution_counts": {"primary": 10},
                "returned_candidate_count": 2,
                "candidate_oxidation_states": [{
                    "oxidation_states_source": "icsd24",
                    "oxidation_states": {"Li": 1, "Fe": 3, "P": 5, "O": -2},
                }, {
                    "oxidation_states_source": "pymatgen_sp",
                    "oxidation_states": {"Li": 1, "Fe": 2, "P": 5, "O": -2},
                }],
            },
        },
    }])
    assert line is not None
    assert "首选候选（pymatgen_sp）" in line
    assert "Fe +2" in line
    assert "完整候选数 10，本次返回前 2 个" in line


def test_smact_answer_flags_low_trust_wiki_set() -> None:
    line = MaterialsAgent._composition_feasibility_answer_line([{
        "tool": "check_composition_feasibility",
        "result": {
            "status": "ok",
            "result": {
                "feasible": True,
                "screen_result": "pass_with_low_trust_oxidation_states_only",
                "oxidation_states_set_quality": "low_trust",
                "solution_counts": {"primary": 3},
                "returned_candidate_count": 1,
                "candidate_oxidation_states": [{
                    "oxidation_states_source": "wiki",
                    "oxidation_states": {"Na": 1, "Cl": -1},
                }],
            },
        },
    }])
    assert line is not None
    assert "低可信 Wikipedia" in line
    assert "必须复核" in line


def test_smact_answer_explains_broad_fallback_without_overclaiming() -> None:
    line = MaterialsAgent._composition_feasibility_answer_line([{
        "tool": "check_composition_feasibility",
        "result": {
            "status": "ok",
            "result": {
                "feasible": None,
                "screen_result": "depends_on_oxidation_states_set",
                "solution_counts": {"broad_icsd24": 1},
                "returned_candidate_count": 1,
                "candidate_oxidation_states": [{
                    "oxidation_states_source": "icsd24",
                    "oxidation_states": {"Mg": 2, "B": -1},
                }],
            },
        },
    }])
    assert line is not None
    assert "仅在 icsd24 宽氧化态集合回退下找到候选" in line
    assert "未在保守 pymatgen_sp 集合中通过" in line
    assert "建议复核" in line
    assert "不代表热力学稳定或实验可合成" in line


def test_simple_identity_question_uses_material_resolver_without_llm() -> None:
    class _NoChatClient:
        timeout = 10

        def chat(self, *args, **kwargs):
            raise AssertionError("LLM must not be called for exact NaCl identity")

    class _TraceStore:
        def new_trace_id(self):
            return "trace_formula"

        def record(self, **kwargs):
            return None

    def resolve_material(query: str, max_candidates: int = 5):
        return {
            "canonical_formula": "NaCl",
            "common_names": ["氯化钠"],
            "composition": {
                "molar_mass_g_mol": 58.44,
                "atom_fractions": {"Na": 0.5, "Cl": 0.5},
            },
            "charge_check": {"charge_neutral": True},
            "phase_candidates": [],
        }

    agent = MaterialsAgent(_NoChatClient())
    agent.trace_store = _TraceStore()
    agent.register("resolve_material", resolve_material)
    result = agent.run("NaCl是什么", answer_mode="auto")
    assert result["evidence"][0]["tool"] == "resolve_material"
    assert "氯化钠" in result["answer"]
    assert "LLM" not in result["answer"]


class _FeasibilityNoChat:
    timeout = 10

    def chat(self, *args, **kwargs):
        raise AssertionError("LLM must not be called for deterministic formula route")


class _FeasibilityTraceStore:
    def new_trace_id(self):
        return "trace_feasibility"

    def record(self, **kwargs):
        return None


def _neutral_resolver(query: str, max_candidates: int = 5):
    return {
        "canonical_formula": query,
        "common_names": [],
        "composition": {
            "molar_mass_g_mol": 157.76,
            "atom_fractions": {
                "Li": 1 / 7,
                "Fe": 1 / 7,
                "P": 1 / 7,
                "O": 4 / 7,
            },
        },
        "charge_check": {"charge_neutral": True},
        "phase_candidates": [],
    }


def _smact_ok(
    formula: str,
    oxidation_states_set: str = "icsd24",
    max_solutions: int = 8,
):
    return {
        "status": "ok",
        "formula": formula,
        "feasible": True,
        "screen_result": "pass",
        "candidate_oxidation_states": [{
            "oxidation_states": {
                "Li": 1,
                "Fe": 2,
                "P": 5,
                "O": -2,
            },
        }],
        "source": "smact:test",
        "caveat": "规则筛查不等于稳定性或可合成性。",
    }


def test_simple_identity_question_does_not_run_smact() -> None:
    def forbidden_feasibility(*args, **kwargs):
        raise AssertionError("SMACT should only run for feasibility intent")

    agent = MaterialsAgent(_FeasibilityNoChat())
    agent.trace_store = _FeasibilityTraceStore()
    agent.register("resolve_material", _neutral_resolver)
    agent.register("check_composition_feasibility", forbidden_feasibility)
    result = agent.run("NaCl是什么", answer_mode="auto")
    assert [item["tool"] for item in result["evidence"]] == [
        "resolve_material",
    ]


def test_explicit_feasibility_question_uses_smact_rule_screen() -> None:
    calls = []

    def feasibility(
        formula: str,
        oxidation_states_set: str = "icsd24",
        max_solutions: int = 8,
    ):
        calls.append((formula, oxidation_states_set, max_solutions))
        return _smact_ok(formula, oxidation_states_set, max_solutions)

    agent = MaterialsAgent(_FeasibilityNoChat())
    agent.trace_store = _FeasibilityTraceStore()
    agent.register("resolve_material", _neutral_resolver)
    agent.register("check_composition_feasibility", feasibility)
    result = agent.run(
        "LiFePO4 的电荷中性吗",
        answer_mode="deterministic",
    )
    assert calls == [("LiFePO4", "icsd24", 8)]
    assert [item["tool"] for item in result["evidence"]] == [
        "resolve_material",
        "check_composition_feasibility",
    ]
    assert "SMACT 规则筛查通过" in result["answer"]
    assert "不代表热力学稳定或实验可合成" in result["answer"]
    assert "[来源: check_composition_feasibility]" in result["answer"]


def test_nonneutral_formula_triggers_smact_automatically() -> None:
    def nonneutral_resolver(query: str, max_candidates: int = 5):
        value = _neutral_resolver(query, max_candidates)
        value["charge_check"] = {
            "charge_neutral": False,
            "total_charge": -4,
        }
        return value

    def feasibility(
        formula: str,
        oxidation_states_set: str = "icsd24",
        max_solutions: int = 8,
    ):
        return {
            "status": "ok",
            "formula": formula,
            "feasible": False,
            "screen_result": "no_charge_neutral_rule_solution",
            "candidate_oxidation_states": [],
            "source": "smact:test",
        }

    agent = MaterialsAgent(_FeasibilityNoChat())
    agent.trace_store = _FeasibilityTraceStore()
    agent.register("resolve_material", nonneutral_resolver)
    agent.register("check_composition_feasibility", feasibility)
    result = agent.run("Li2O3是什么材料", answer_mode="auto")
    assert result["evidence"][-1]["tool"] == "check_composition_feasibility"
    assert "SMACT 规则筛查未找到" in result["answer"]
    assert "不等于材料一定不存在" in result["answer"]


def test_decimal_stoichiometry_reaches_smact_without_truncation() -> None:
    calls = []

    def feasibility(
        formula: str,
        oxidation_states_set: str = "icsd24",
        max_solutions: int = 8,
    ):
        calls.append(formula)
        return _smact_ok(formula, oxidation_states_set, max_solutions)

    formula = "LiMn0.5Fe0.375Mg0.125BO3"
    agent = MaterialsAgent(_FeasibilityNoChat())
    agent.trace_store = _FeasibilityTraceStore()
    agent.register("resolve_material", _neutral_resolver)
    agent.register("check_composition_feasibility", feasibility)
    result = agent.run(
        f"{formula} 的电荷中性吗",
        answer_mode="deterministic",
    )
    assert calls == [formula]
    assert result["evidence"][-1]["args"]["formula"] == formula
    assert "SMACT 规则筛查通过" in result["answer"]
