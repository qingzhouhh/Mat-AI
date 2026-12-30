"""成分解析与化学可行性筛查 MCP server。

工具契约：
- name: parse_composition
- name: resolve_material
- name: check_composition_feasibility
- effects: [read]   data_class: [public]
- idempotent: true   authorization: public
"""
from __future__ import annotations

import re
from collections import OrderedDict
from fractions import Fraction
from functools import lru_cache
from math import gcd, lcm
from pathlib import Path
from typing import Any

from mcp_servers._compat import make_server, register_tools, run_stdio

# 常用元素原子量（覆盖材料科学 95% 场景）
ATOMIC_MASS: dict[str, float] = {
    "H": 1.008, "He": 4.0026, "Li": 6.94, "Be": 9.0122, "B": 10.81, "C": 12.011,
    "N": 14.007, "O": 15.999, "F": 18.998, "Ne": 20.180, "Na": 22.990, "Mg": 24.305,
    "Al": 26.982, "Si": 28.085, "P": 30.974, "S": 32.06, "Cl": 35.45, "Ar": 39.948,
    "K": 39.098, "Ca": 40.078, "Sc": 44.956, "Ti": 47.867, "V": 50.942, "Cr": 51.996,
    "Mn": 54.938, "Fe": 55.845, "Co": 58.933, "Ni": 58.693, "Cu": 63.546, "Zn": 65.38,
    "Ga": 69.723, "Ge": 72.630, "As": 74.922, "Se": 78.971, "Br": 79.904, "Kr": 83.798,
    "Rb": 85.468, "Sr": 87.62, "Y": 88.906, "Zr": 91.224, "Nb": 92.906, "Mo": 95.95,
    "Tc": 98.0, "Ru": 101.07, "Rh": 102.91, "Pd": 106.42, "Ag": 107.87, "Cd": 112.41,
    "In": 114.82, "Sn": 118.71, "Sb": 121.76, "Te": 127.60, "I": 126.90, "Xe": 131.29,
    "Cs": 132.91, "Ba": 137.33, "La": 138.91, "Ce": 140.12, "Pr": 140.91, "Nd": 144.24,
    "Sm": 150.36, "Eu": 151.96, "Gd": 157.25, "Tb": 158.93, "Dy": 162.50, "Ho": 164.93,
    "Er": 167.26, "Tm": 168.93, "Yb": 173.05, "Lu": 174.97, "Hf": 178.49, "Ta": 180.95,
    "W": 183.84, "Re": 186.21, "Os": 190.23, "Ir": 192.22, "Pt": 195.08, "Au": 196.97,
    "Hg": 200.59, "Tl": 204.38, "Pb": 207.2, "Bi": 208.98, "Th": 232.04, "U": 238.03,
}

_TOKEN = re.compile(r"([A-Z][a-z]?)(\d*\.?\d*)")
ROOT = Path(__file__).resolve().parents[1]

COMMON_OXIDATION_STATES = {
    "Li": 1, "Na": 1, "K": 1, "Mg": 2, "Ca": 2, "Al": 3,
    "O": -2, "S": -2, "F": -1, "Cl": -1, "Br": -1, "I": -1,
}

MATERIAL_ALIASES = {
    "氯化钠": "NaCl",
    "食盐": "NaCl",
    "sodium chloride": "NaCl",
    "氧化锂": "Li2O",
    "lithium oxide": "Li2O",
    "过氧化锂": "Li2O2",
    "lithium peroxide": "Li2O2",
    "钴酸锂": "LiCoO2",
    "lithium cobalt oxide": "LiCoO2",
    "磷酸铁锂": "LiFePO4",
    "lithium iron phosphate": "LiFePO4",
    "二氧化钛": "TiO2",
    "titanium dioxide": "TiO2",
    "氧化铝": "Al2O3",
    "aluminum oxide": "Al2O3",
    "二氧化硅": "SiO2",
    "silica": "SiO2",
    "YAG": "Y3Al5O12",
    "钇铝石榴石": "Y3Al5O12",
    "yttrium aluminum garnet": "Y3Al5O12",
}

_AMBIGUOUS_UPPERCASE_ACRONYM = re.compile(r"^[A-Z]{3,}$")


def is_ambiguous_uppercase_acronym(value: str) -> bool:
    """Return True for bare all-caps abbreviations such as YAG or YSZ.

    Element symbols are case-sensitive.  Treating every string that can be
    partitioned into element symbols as a chemical formula turns common
    material abbreviations into unrelated compounds (for example YAG into
    YAg).  Three or more uppercase letters without stoichiometric digits are
    therefore handled as possible abbreviations, not formulas.
    """
    token = re.sub(r"\s+", "", str(value or ""))
    if _AMBIGUOUS_UPPERCASE_ACRONYM.fullmatch(token):
        return True
    return any(
        _AMBIGUOUS_UPPERCASE_ACRONYM.fullmatch(alias)
        and token == alias.lower()
        for alias in MATERIAL_ALIASES
    )


def find_material_alias(query: str) -> tuple[str, str] | None:
    """Return ``(matched_alias, canonical_formula)`` for a controlled alias.

    Alias matching is exact first and then whole-token based.  This avoids
    substring collisions such as ``YAG`` matching ``YAg`` or an unrelated
    longer word.
    """
    value = str(query or "").strip()
    if not value:
        return None
    lowered = value.lower()
    for alias, target in MATERIAL_ALIASES.items():
        if is_ambiguous_uppercase_acronym(alias):
            if value in {alias, alias.lower()}:
                return alias, target
        elif alias.lower() == lowered:
            return alias, target
    for alias, target in sorted(
        MATERIAL_ALIASES.items(),
        key=lambda item: len(item[0]),
        reverse=True,
    ):
        alias_lower = alias.lower()
        if not alias_lower:
            continue
        if alias_lower.isascii() and alias_lower.replace(" ", "").isalnum():
            alias_pattern = (
                rf"(?:{re.escape(alias)}|{re.escape(alias_lower)})"
                if is_ambiguous_uppercase_acronym(alias)
                else re.escape(alias)
            )
            pattern = re.compile(
                rf"(?<![A-Za-z0-9]){alias_pattern}(?![A-Za-z0-9])",
                0 if is_ambiguous_uppercase_acronym(alias) else re.IGNORECASE,
            )
            if pattern.search(value):
                return alias, target
        elif alias_lower in lowered:
            return alias, target
    return None


@lru_cache(maxsize=512)
def _partition_symbols(value: str) -> tuple[str, ...] | None:
    if not value:
        return ()
    candidates = []
    for width in (2, 1):
        if len(value) < width:
            continue
        symbol = value[:width].capitalize()
        if symbol not in ATOMIC_MASS:
            continue
        rest = _partition_symbols(value[width:])
        if rest is not None:
            candidates.append((symbol, *rest))
    return min(candidates, key=len) if candidates else None


def normalize_formula(formula: str) -> str | None:
    """Normalize case and boundaries, including NaCL and decimal stoichiometries."""
    token = re.sub(r"\s+", "", str(formula or ""))
    if not token or is_ambiguous_uppercase_acronym(token):
        return None
    output = []
    matches = list(re.finditer(
        r"([A-Za-z]+)(\d+(?:\.\d+)?)?",
        token,
    ))
    if not matches or "".join(
        match.group(0) for match in matches
    ) != token:
        return None
    for match in matches:
        symbols = _partition_symbols(match.group(1))
        if symbols is None:
            return None
        count = match.group(2)
        output.extend(symbols[:-1])
        output.append(
            f"{symbols[-1]}{count}" if count else symbols[-1]
        )
    return "".join(output)


def parse_composition(formula: str) -> dict[str, Any]:
    """解析化学式，返回元素、原子数、原子分数、质量分数与摩尔质量。"""
    cleaned = re.sub(r"\s+", "", str(formula or ""))
    if not cleaned:
        return {"status": "error", "error": "empty_formula", "source": "local_parser"}
    if is_ambiguous_uppercase_acronym(cleaned):
        return {
            "status": "error",
            "error": "ambiguous_uppercase_acronym",
            "formula": cleaned,
            "message": "全大写缩写不能直接按元素符号拆分；请提供化学式或先解析材料别名。",
            "source": "local_parser",
        }
    normalized = normalize_formula(cleaned)
    if normalized is None:
        return {
            "status": "error",
            "error": "invalid_formula",
            "formula": cleaned,
            "message": "化学式包含不支持的字符、非法计量写法或无法识别的元素符号。",
            "source": "local_parser",
        }
    formula = normalized
    counts: OrderedDict[str, float] = OrderedDict()
    for sym, num in _TOKEN.findall(formula):
        if sym not in ATOMIC_MASS:
            return {"status": "error", "error": "unknown_element", "element": sym, "source": "local_parser"}
        counts[sym] = counts.get(sym, 0.0) + (float(num) if num else 1.0)

    if not counts:
        return {"status": "error", "error": "empty_formula", "source": "local_parser"}

    total_atoms = sum(counts.values())
    molar_mass = sum(ATOMIC_MASS[s] * n for s, n in counts.items())
    atom_frac = {s: round(n / total_atoms, 4) for s, n in counts.items()}
    mass_frac = {s: round(ATOMIC_MASS[s] * n / molar_mass, 4) for s, n in counts.items()}

    return {
        "status": "ok",
        "formula": formula,
        "elements": list(counts.keys()),
        "atom_counts": {s: int(n) if n.is_integer() else n for s, n in counts.items()},
        "atom_fractions": atom_frac,
        "mass_fractions": mass_frac,
        "molar_mass_g_mol": round(molar_mass, 3),
        "source": "local_parser",
    }


@lru_cache(maxsize=256)
def _document_heading(source_path: str) -> str | None:
    """Read a real Markdown document heading instead of guessing from a chunk."""
    try:
        path = Path(source_path)
        if not path.is_file():
            return None
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            for _ in range(30):
                line = handle.readline()
                if not line:
                    break
                stripped = line.strip()
                if stripped.startswith("# ") and len(stripped) > 2:
                    return stripped[2:].strip()[:180]
    except OSError:
        return None
    return None


def resolve_material(
    query: str,
    max_candidates: int = 5,
) -> dict[str, Any]:
    """Resolve a formula/name into composition and local phase evidence."""
    value = str(query or "").strip()
    if not value:
        return {
            "status": "error",
            "error": "query_required",
            "source": "material_resolver",
        }
    alias_match = find_material_alias(value)
    formula = alias_match[1] if alias_match else None
    formula = formula or normalize_formula(value)
    if formula is None:
        if is_ambiguous_uppercase_acronym(value):
            return {
                "status": "needs_review",
                "query": value,
                "error": "ambiguous_material_acronym",
                "message": "全大写缩写不能直接拆成元素符号；请补充材料全称、化学式或晶型。",
                "source": "material_resolver",
            }
        return {
            "status": "needs_review",
            "query": value,
            "error": "formula_or_material_name_not_recognized",
            "source": "material_resolver",
        }

    composition = parse_composition(formula)
    if composition.get("status") != "ok":
        return {
            "status": "error",
            "query": value,
            "canonical_formula": formula,
            "composition": composition,
            "source": "material_resolver",
        }

    aliases = [
        alias for alias, target in MATERIAL_ALIASES.items()
        if target == formula
    ]
    charge_check = None
    counts = composition.get("atom_counts") or {}
    if counts and all(
        element in COMMON_OXIDATION_STATES
        for element in counts
    ):
        total_charge = sum(
            float(count) * COMMON_OXIDATION_STATES[element]
            for element, count in counts.items()
        )
        charge_check = {
            "oxidation_states": {
                element: COMMON_OXIDATION_STATES[element]
                for element in counts
            },
            "total_charge": round(total_charge, 6),
            "charge_neutral": abs(total_charge) < 1e-9,
            "basis": "common oxidation states heuristic",
        }

    phase_candidates: list[dict[str, Any]] = []
    try:
        from agent.xrd_phase_db import load_phase_catalog

        for entry in load_phase_catalog().get("phases", []):
            if entry.get("formula") != formula or not entry.get("available"):
                continue
            phase_name = str(entry.get("phase") or entry.get("id") or "未知晶型")
            alias_text = "、".join(
                str(item)
                for item in [
                    *aliases,
                    entry.get("phase"),
                    entry.get("id"),
                    *(entry.get("aliases") or []),
                ]
                if item
            )
            phase_candidates.append({
                "title": f"{formula} 晶体结构：{phase_name}（本地已验证 CIF）",
                "snippet": (
                    f"本地已验证基准相；空间群 {entry.get('space_group') or '未登记'}；"
                    f"别名：{alias_text}"
                ),
                "source": "mat-ai://local-phase-catalog",
                "score": 100.0,
                "chunk_id": entry.get("id"),
                "phase_id": entry.get("id"),
                "availability": "local_verified_cif",
            })
    except (ImportError, OSError, ValueError):
        # Composition resolution remains useful when an optional phase catalog is unavailable.
        pass

    literature_candidates: list[dict[str, Any]] = []
    index_file = ROOT / "data/index.json"
    candidate_limit = max(1, min(20, int(max_candidates)))
    if index_file.is_file():
        from agent.retriever import load_index_cached, search as bm25_search

        index = load_index_cached(index_file)
        # Chemical formulas are case-sensitive (Co != CO).  Require token
        # boundaries so a short formula cannot match inside a longer word or
        # a different capitalization.
        formula_pattern = re.compile(
            rf"(?<![A-Za-z]){re.escape(formula)}(?![A-Za-z0-9])"
        )
        for hit in bm25_search(
            formula,
            index,
            max(30, candidate_limit * 6),
        ):
            text = str(hit.get("text") or "")
            match = formula_pattern.search(text)
            if not match:
                continue
            source = str(hit.get("source") or "")
            title = _document_heading(source) or f"{formula} 本地文献片段"
            snippet_start = max(0, match.start() - 120)
            literature_candidates.append({
                "title": title,
                "snippet": text[snippet_start: snippet_start + 500].strip(),
                "source": hit.get("source"),
                "score": hit.get("score"),
                "chunk_id": hit.get("chunk_id"),
                "match_type": "exact_case_sensitive_formula_token",
            })
            if len(literature_candidates) >= max(30, candidate_limit * 6):
                break
    alias_terms = [alias.lower() for alias in aliases]
    phase_candidates.sort(
        key=lambda item: (
            any(
                alias in (
                    str(item.get("title") or "")
                    + str(item.get("snippet") or "")
                ).lower()
                for alias in alias_terms
            ),
            str(item.get("title") or "").lower().startswith(
                f"问：{formula.lower()}"
            ),
            -(
                f"{formula.lower()} structure type"
                in str(item.get("snippet") or "").lower()
            ),
            float(item.get("score") or 0.0),
        ),
        reverse=True,
    )
    phase_candidates = phase_candidates[:candidate_limit]
    literature_candidates = sorted(
        literature_candidates,
        key=lambda item: (
            str(item.get("title") or "").lower().startswith(
                f"问：{formula.lower()}"
            ),
            float(item.get("score") or 0.0),
        ),
        reverse=True,
    )[:candidate_limit]

    suspicious = bool(
        charge_check and not charge_check["charge_neutral"]
    )
    matched_alias = alias_match[0] if alias_match else None
    # An exact, parsed formula is sufficient for the resolver's composition
    # scope even when the optional local phase catalog has no CIF match.  Keep
    # that limitation explicit in `resolution`/`limitations`; marking the whole
    # tool result for review would incorrectly reject deterministic molar-mass
    # and mass-fraction calculations.
    status = "degraded" if suspicious else "ok"
    resolution = (
        "local_exact_candidate"
        if phase_candidates
        else "alias_composition_only"
        if matched_alias
        else "literature_mentions_only"
        if literature_candidates
        else "composition_only"
    )
    confidence = (
        0.9
        if phase_candidates and not suspicious
        else 0.65
        if phase_candidates
        else 0.82
        if matched_alias and not suspicious
        else 0.65
        if matched_alias
        else 0.55
        if literature_candidates
        else 0.45
    )
    return {
        "status": status,
        "query": value,
        "matched_alias": matched_alias,
        "canonical_formula": formula,
        "common_names": aliases,
        "composition": composition,
        "charge_check": charge_check,
        "phase_candidates": phase_candidates,
        "literature_candidates": literature_candidates,
        "resolution": resolution,
        "confidence": confidence,
        "limitations": [
            "Local resolver does not contain a complete ICSD/COD phase database",
            "Literature mentions are retrieval clues and are not verified crystal phases",
            "No crystal structure is returned unless an exact local phase record exists",
        ],
        "source": "material_resolver",
    }


# ##20261216 qing.zhou [SMACT] [PROJECT-ONLY]
# 官方 MatCurvs 没有成分可行性工具；这里用 SMACT 做只读规则筛查，
# 明确区分“满足电荷/电负性规则”与“热力学稳定或实验可合成”。
_SMACT_OXIDATION_SETS = frozenset({
    "icsd24",
    "icsd16",
    "smact14",
    "pymatgen_sp",
    "wiki",
})
_SMACT_OXIDATION_SET_QUALITY = {
    "pymatgen_sp": "conservative",
    "icsd24": "broad_screened",
    "icsd16": "broad_screened",
    "smact14": "broad_screened",
    "wiki": "low_trust",
}
_MAX_SMACT_ELEMENTS = 10
_MAX_RATIO_SCALE = 10000


def _integer_composition_ratio(
    amounts: dict[str, float],
) -> dict[str, int] | None:
    """Convert a (possibly fractional) composition to a reduced integer ratio."""
    fractions: list[tuple[str, Fraction]] = []
    scale = 1
    for symbol, raw_amount in amounts.items():
        amount = float(raw_amount)
        if amount <= 0:
            return None
        fraction = Fraction(amount).limit_denominator(1000)
        if abs(float(fraction) - amount) > max(1e-9, amount * 1e-6):
            return None
        fractions.append((symbol, fraction))
        scale = lcm(scale, fraction.denominator)
        if scale > _MAX_RATIO_SCALE:
            return None
    counts = [int(fraction * scale) for _, fraction in fractions]
    divisor = 0
    for count in counts:
        divisor = gcd(divisor, count)
    if divisor <= 0:
        return None
    return {
        symbol: count // divisor
        for (symbol, _), count in zip(fractions, counts, strict=True)
    }


def _smact_solutions(
    elements: list[Any],
    ratio: dict[str, int],
    oxidation_states_set: str,
    max_solutions: int,
) -> tuple[list[dict[str, Any]], int]:
    from smact.screening import smact_filter

    symbols = [element.symbol for element in elements]
    stoichs = [[ratio[symbol]] for symbol in symbols]
    raw_solutions = smact_filter(
        elements,
        stoichs=stoichs,
        oxidation_states_set=oxidation_states_set,
    )
    solutions: list[dict[str, Any]] = []
    seen: set[tuple[int, ...]] = set()
    total_unique = 0
    for solution_symbols, oxidation_states, _ in raw_solutions:
        key = tuple(int(value) for value in oxidation_states)
        if key in seen:
            continue
        seen.add(key)
        total_unique += 1
        if len(solutions) >= max_solutions:
            continue
        solutions.append({
            "oxidation_states": {
                str(symbol): int(state)
                for symbol, state in zip(
                    solution_symbols,
                    oxidation_states,
                    strict=True,
                )
            },
            "oxidation_states_source": oxidation_states_set,
            "charge_neutral": True,
            "pauling_electronegativity_test": True,
        })
    return solutions, total_unique


@lru_cache(maxsize=256)
def _check_composition_feasibility_cached(
    formula: str,
    oxidation_states_set: str,
    max_solutions: int,
) -> dict[str, Any]:
    from importlib.metadata import version

    from pymatgen.core import Composition
    from smact import Element, metals
    from smact.screening import smact_validity

    raw_formula = str(formula or "").strip()
    normalized = normalize_formula(raw_formula) or raw_formula
    oxidation_set_quality = _SMACT_OXIDATION_SET_QUALITY.get(
        oxidation_states_set,
        "unknown",
    )
    try:
        composition = Composition(normalized)
    except Exception as exc:
        return {
            "status": "error",
            "error": "invalid_formula",
            "formula": raw_formula,
            "detail": f"{type(exc).__name__}: {exc}",
            "source": "smact",
        }

    amounts = {
        str(symbol): float(amount)
        for symbol, amount in composition.get_el_amt_dict().items()
    }
    elements_info = {
        symbol: {
            "amount": round(amount, 8),
            "metal": symbol in metals,
        }
        for symbol, amount in amounts.items()
    }
    if len(amounts) > _MAX_SMACT_ELEMENTS:
        return {
            "status": "ok",
            "formula": normalized,
            "pymatgen_formula": composition.formula,
            "elements": elements_info,
            "oxidation_states_set": oxidation_states_set,
            "feasible": None,
            "screen_result": "inconclusive_too_many_elements",
            "candidate_oxidation_states": [],
            "returned_candidate_count": 0,
            "solution_counts": {
                "primary": None,
                "conservative_pymatgen_sp": None,
                "broad_icsd24": None,
            },
            "candidate_counts": {
                "conservative_pymatgen_sp": 0,
                "primary_extra": 0,
                "broad_icsd24_fallback": 0,
                "total": 0,
            },
            "oxidation_states_set_quality": oxidation_set_quality,
            "review_required": True,
            "source": f"smact:{version('smact')}",
            "caveat": (
                f"元素数超过 {_MAX_SMACT_ELEMENTS}，未执行穷举氧化态筛查；"
                "这不是“不可行”的结论。"
            ),
        }

    ratio = _integer_composition_ratio(amounts)
    if ratio is None:
        return {
            "status": "ok",
            "formula": normalized,
            "pymatgen_formula": composition.formula,
            "elements": elements_info,
            "oxidation_states_set": oxidation_states_set,
            "feasible": None,
            "screen_result": "inconclusive_non_integer_ratio",
            "candidate_oxidation_states": [],
            "returned_candidate_count": 0,
            "solution_counts": {
                "primary": None,
                "conservative_pymatgen_sp": None,
                "broad_icsd24": None,
            },
            "candidate_counts": {
                "conservative_pymatgen_sp": 0,
                "primary_extra": 0,
                "broad_icsd24_fallback": 0,
                "total": 0,
            },
            "oxidation_states_set_quality": oxidation_set_quality,
            "review_required": True,
            "source": f"smact:{version('smact')}",
            "caveat": (
                "该小数组成无法在安全范围内转换为整数化学计量比，"
                "未给出可行性结论。"
            ),
        }

    try:
        elements = [Element(symbol) for symbol in ratio]
    except (KeyError, ValueError) as exc:
        return {
            "status": "error",
            "error": "unsupported_element",
            "formula": raw_formula,
            "element": getattr(exc, "args", [""])[0],
            "source": "smact",
        }
    primary_solutions, primary_total = _smact_solutions(
        elements,
        ratio,
        oxidation_states_set,
        max_solutions,
    )
    if oxidation_states_set == "pymatgen_sp":
        conservative_solutions = primary_solutions
        conservative_total = primary_total
    else:
        conservative_solutions, conservative_total = _smact_solutions(
            elements,
            ratio,
            "pymatgen_sp",
            max_solutions,
        )

    # Only evaluate icsd24 when it is the requested set or when the
    # requested/conservative sets have no candidates. Unconditionally
    # evaluating every set would add avoidable work for complex formulas.
    if oxidation_states_set == "icsd24":
        broad_solutions = primary_solutions
        broad_total: int | None = primary_total
    elif primary_total == 0 and conservative_total == 0:
        broad_solutions, broad_total = _smact_solutions(
            elements,
            ratio,
            "icsd24",
            max_solutions,
        )
    else:
        broad_solutions = []
        broad_total = None

    ordered_solutions: list[dict[str, Any]] = []
    seen: set[tuple[tuple[str, int], ...]] = set()
    candidate_counts = {
        "conservative_pymatgen_sp": 0,
        "primary_extra": 0,
        "broad_icsd24_fallback": 0,
        "total": 0,
    }

    def append_limited(solutions: list[dict[str, Any]], category: str) -> None:
        for solution in solutions:
            if len(ordered_solutions) >= max_solutions:
                break
            key = tuple(sorted(solution["oxidation_states"].items()))
            if key in seen:
                continue
            seen.add(key)
            ordered_solutions.append(solution)
            candidate_counts[category] += 1

    # Conservative pymatgen_sp candidates are always shown first. Extra
    # candidates from the requested set follow, deduplicated by states.
    append_limited(conservative_solutions, "conservative_pymatgen_sp")
    if oxidation_states_set != "pymatgen_sp":
        append_limited(primary_solutions, "primary_extra")

    if ordered_solutions:
        feasible: bool | None = True
        if conservative_total > 0:
            screen_result = "pass"
        elif oxidation_set_quality == "low_trust":
            screen_result = "pass_with_low_trust_oxidation_states_only"
        else:
            screen_result = "pass_with_broad_oxidation_states_only"
    else:
        feasible = None
        if composition.is_element:
            screen_result = "not_applicable_single_element"
        elif all(symbol in metals for symbol in amounts):
            screen_result = "not_applicable_alloy_or_intermetallic"
        else:
            try:
                mixed_valence_valid = bool(smact_validity(
                    composition,
                    oxidation_states_set=oxidation_states_set,
                    include_alloys=True,
                    mixed_valence=True,
                ))
            except Exception:
                mixed_valence_valid = False
            if mixed_valence_valid:
                screen_result = "mixed_valence_required"
            elif broad_total:
                screen_result = "depends_on_oxidation_states_set"
            else:
                feasible = False
                screen_result = "no_charge_neutral_rule_solution"

    if not ordered_solutions and broad_total:
        append_limited(broad_solutions, "broad_icsd24_fallback")

    candidate_counts["total"] = len(ordered_solutions)
    returned_candidate_count = len(ordered_solutions)
    review_reasons: list[str] = []
    if feasible is None:
        review_reasons.append("inconclusive_rule_screen")
    if feasible is True and conservative_total == 0:
        review_reasons.append("no_conservative_oxidation_state_candidate")
    if oxidation_set_quality == "low_trust":
        review_reasons.append("low_trust_oxidation_states_set")

    caveat_parts = [
        "SMACT 只做化学计量电荷中性与 Pauling 电负性规则筛查；"
        "pass 不代表热力学稳定或实验可合成，fail 也不能单独证明材料不存在。",
    ]
    if oxidation_set_quality == "low_trust":
        caveat_parts.append(
            "当前使用 Wikipedia 氧化态集合（wiki），候选价态可信度低，必须人工复核。"
        )
    if feasible is True and conservative_total == 0:
        caveat_parts.append(
            "候选仅在较宽氧化态集合下通过，未在 pymatgen_sp 保守集合中检出。"
        )
    if max(primary_total, conservative_total) == 0 and broad_total:
        caveat_parts.append(
            "仅在回退到 icsd24 宽氧化态集合时找到候选，结论取决于价态集合选择。"
        )

    return {
        "status": "ok",
        "formula": normalized,
        "pymatgen_formula": composition.formula,
        "reduced_formula": composition.reduced_formula,
        "elements": elements_info,
        "integer_ratio": ratio,
        "oxidation_states_set": oxidation_states_set,
        "oxidation_states_set_quality": oxidation_set_quality,
        "conservative_oxidation_states_set": "pymatgen_sp",
        "feasible": feasible,
        "screen_result": screen_result,
        "candidate_oxidation_states": ordered_solutions,
        "returned_candidate_count": returned_candidate_count,
        "solution_counts": {
            "primary": primary_total,
            "conservative_pymatgen_sp": conservative_total,
            "broad_icsd24": broad_total,
        },
        "candidate_counts": candidate_counts,
        "source": f"smact:{version('smact')}+pymatgen:{version('pymatgen')}",
        "review_required": bool(review_reasons),
        "review_reasons": review_reasons,
        "caveat": " ".join(caveat_parts),
    }


def check_composition_feasibility(
    formula: str,
    oxidation_states_set: str = "icsd24",
    max_solutions: int = 8,
) -> dict[str, Any]:
    """Screen a composition with SMACT charge/electronegativity rules.

    This is a chemical-plausibility screening tool, not a thermodynamic
    stability or synthesizability predictor.
    """
    raw_formula = str(formula or "").strip()
    if not raw_formula:
        return {
            "status": "error",
            "error": "empty_formula",
            "source": "smact",
        }
    chosen_set = str(oxidation_states_set or "icsd24").strip().lower()
    if chosen_set not in _SMACT_OXIDATION_SETS:
        return {
            "status": "error",
            "error": "invalid_oxidation_states_set",
            "supported_oxidation_states_sets": sorted(_SMACT_OXIDATION_SETS),
            "source": "smact",
        }
    try:
        limit = max(1, min(20, int(max_solutions)))
    except (TypeError, ValueError):
        return {
            "status": "error",
            "error": "invalid_max_solutions",
            "source": "smact",
        }
    try:
        return _check_composition_feasibility_cached(
            raw_formula,
            chosen_set,
            limit,
        )
    except ImportError as exc:
        return {
            "status": "degraded",
            "formula": raw_formula,
            "feasible": None,
            "screen_result": "smact_unavailable",
            "candidate_oxidation_states": [],
            "returned_candidate_count": 0,
            "solution_counts": {
                "primary": None,
                "conservative_pymatgen_sp": None,
                "broad_icsd24": None,
            },
            "candidate_counts": {
                "conservative_pymatgen_sp": 0,
                "primary_extra": 0,
                "broad_icsd24_fallback": 0,
                "total": 0,
            },
            "oxidation_states_set_quality": _SMACT_OXIDATION_SET_QUALITY.get(
                chosen_set,
                "unknown",
            ),
            "review_required": True,
            "source": "smact",
            "caveat": f"SMACT 或依赖未安装，未输出可行性判断：{type(exc).__name__}",
        }


def warmup_material_resolver() -> dict[str, Any]:
    """Load the shared BM25 index before the first material lookup."""
    index_file = ROOT / "data/index.json"
    if not index_file.is_file():
        return {"warmed": False, "reason": "shared_index_missing"}
    from agent.retriever import load_index_cached

    index = load_index_cached(index_file)
    return {
        "warmed": True,
        "chunks": len(index.get("chunks") or []),
    }


warmup_server = warmup_material_resolver


mcp = make_server("materials-structure")
register_tools(mcp, {
    "parse_composition_tool": parse_composition,
    "resolve_material_tool": resolve_material,
    "check_composition_feasibility": check_composition_feasibility,
})


if __name__ == "__main__":
    run_stdio(mcp)
