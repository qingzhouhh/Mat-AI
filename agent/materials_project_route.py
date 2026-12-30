"""Deterministic routing and concise answers for Materials Project requests.

# ##20261218 qing.zhou [PROJECT-ONLY]
# MP queries are deterministic database lookups, not open-ended generation.
# This router covers the common query/screen/compare intents so the
# default path is fast and auditable; unsupported wording still falls through
# to the normal planner, where the same capability-level tools are used.
"""
from __future__ import annotations

import re
from typing import Any


# Materials Project IDs are ASCII tokens embedded in Chinese or English text.
# Word boundaries do not work when the ID is followed directly by CJK text,
# e.g. "mp-19017的带隙"; use explicit ASCII alphanumeric lookarounds instead.
_MP_ID_RE = re.compile(
    r"(?<![A-Za-z0-9])mp-[A-Za-z0-9]+(?![A-Za-z0-9])",
    flags=re.IGNORECASE,
)
_MP_ID_CONCEPT_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:mp|material)[-_\s]?ids?(?![A-Za-z0-9])",
    flags=re.IGNORECASE,
)


def _current_text(question: str) -> str:
    return str(question or "").rsplit("当前问题：", 1)[-1].strip()


def _dedupe(values: list[str]) -> list[str]:
    output: list[str] = []
    for value in values:
        if value and value not in output:
            output.append(value)
    return output


def _mp_id_mentions(text: str) -> list[tuple[str, int, int]]:
    """Return canonical mp-id mentions with source spans."""
    found = list(_MP_ID_RE.finditer(text))
    # `mp-id` 是 Materials Project 编号字段的概念名，不是真实材料 ID。
    # 真实 ID 至少含一个数字后缀（如 mp-149、mp-1020122）。
    concept_tokens = {"id", "material", "materials", "identifier", "code"}
    return [
        ("mp-" + match.group(0)[3:], match.start(), match.end())
        for match in found
        if match.group(0)[3:].strip().lower() not in concept_tokens
    ]


def _mp_ids(text: str) -> list[str]:
    return _dedupe([value for value, _, _ in _mp_id_mentions(text)])


def _is_mp_id_concept_question(lowered: str) -> bool:
    """识别在询问 mp-id 概念而非查询具体材料的语句。"""
    if not _MP_ID_CONCEPT_RE.search(lowered):
        return False
    definition_patterns = (
        "是什么",
        "什么意思",
        "含义",
        "格式",
        "怎么命名",
        "怎么获取",
        "what is",
        "what does",
        "meaning",
        "format",
    )
    return any(token in lowered for token in definition_patterns)


def is_mp_id_concept_question(question: str) -> bool:
    """对外提供 mp-id 概念题判断，供 Agent 工具调用边界复用。"""
    return _is_mp_id_concept_question(_current_text(question).lower())


def materials_project_concept_answer(question: str) -> str | None:
    """为 mp-id 概念题生成不依赖数据库和 LLM 的确定性解释。"""
    if not is_mp_id_concept_question(question):
        return None
    return (
        "Materials Project 的 mp-id 是数据库为每个材料条目分配的唯一编号，"
        "通常写成 mp- 加数字的形式。它用于精确查询单个材料条目，不是 API Key，"
        "也不等同于化学式或样品名；若要查具体材料，可提供完整 mp-id、化学式或材料名。"
    )


def _formula_mentions(text: str) -> list[tuple[str, int, int]]:
    """Extract normalized formula-like tokens and their source spans."""
    from pymatgen.core import Composition

    from mcp_servers.structure import normalize_formula

    stop = {
        "XRD", "XPS", "Raman", "Materials", "Project", "MP", "eV", "meV",
        "CIF", "DFT", "MLIP", "API", "JSON", "CSV", "REST", "Li-ion",
    }
    output: list[tuple[str, int, int]] = []
    for match in re.finditer(
        r"(?<![A-Za-z0-9])[A-Za-z][A-Za-z0-9.]*",
        text,
    ):
        token = match.group(0)
        if token in stop or token.lower() in {
            item.lower() for item in stop
        } | {"band", "gap", "bandgap", "energy", "above", "hull", "formation"}:
            continue
        if sum(1 for char in token if char.isupper()) < 2:
            continue
        normalized = normalize_formula(token)
        if not normalized:
            continue
        try:
            composition = Composition(normalized)
        except Exception:
            continue
        if len(composition.elements) < 2:
            continue
        output.append((normalized, match.start(), match.end()))
    return output


def _formula_candidates(text: str) -> list[str]:
    """Extract formula-like tokens while rejecting ordinary English words."""
    return _dedupe([value for value, _, _ in _formula_mentions(text)])


def extract_formula_mentions(text: str) -> list[tuple[str, int, int]]:
    """Public formula-span helper shared by deterministic material routers."""
    return _formula_mentions(text)


def _annotation_formula(content: str) -> str | None:
    """Return a formula when a parenthetical label is a bare chemical formula."""
    from pymatgen.core import Composition

    from mcp_servers.structure import normalize_formula

    cleaned = re.sub(
        r"^(?:化学式|实际化学式|formula|即|标注为|记为|实际为)\s*[:：=]?\s*",
        "",
        str(content or "").strip(),
        flags=re.IGNORECASE,
    ).strip()
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9.]*", cleaned):
        return None
    normalized = normalize_formula(cleaned)
    if not normalized:
        return None
    try:
        composition = Composition(normalized)
    except Exception:
        return None
    return normalized if composition.elements else None


def _mp_id_formula_annotations(
    text: str,
) -> list[dict[str, Any]]:
    """Parse ``mp-xxxx（Fe2O3）`` as a label/annotation, not another entity."""
    output: list[dict[str, Any]] = []
    pattern = re.compile(
        r"(?<![A-Za-z0-9])(mp-[A-Za-z0-9]+)\b\s*[（(]([^（）()]{1,80})[）)]",
        flags=re.IGNORECASE,
    )
    known_ids = {
        value.lower() for value, _, _ in _mp_id_mentions(text)
    }
    for match in pattern.finditer(text):
        identifier = "mp-" + match.group(1)[3:]
        if identifier.lower() not in known_ids:
            continue
        annotated_formula = _annotation_formula(match.group(2))
        if not annotated_formula:
            continue
        output.append({
            "identifier": identifier,
            "annotated_formula": annotated_formula,
            "span": [match.start(), match.end()],
        })
    return output


def _comparison_identifiers(
    text: str,
    id_mentions: list[tuple[str, int, int]],
    formula_mentions: list[tuple[str, int, int]],
    annotations: list[dict[str, Any]],
) -> list[str]:
    """Build comparison objects in source order without parenthetical aliases."""
    events: list[tuple[int, int, str]] = [
        (start, 0, value) for value, start, _ in id_mentions
    ]
    for value, start, _ in formula_mentions:
        inside_annotation = any(
            int(item["span"][0]) <= start < int(item["span"][1])
            and str(item["annotated_formula"]).casefold() == value.casefold()
            for item in annotations
        )
        if not inside_annotation:
            events.append((start, 1, value))
    events.sort(key=lambda item: (item[0], item[1], item[2]))
    return _dedupe([value for _, _, value in events])


def _parse_compare_properties(text: str) -> list[str]:
    """Map only explicitly requested comparison fields to tool contracts."""
    terms = (
        ("band_gap_eV", ("带隙", "band gap", "bandgap")),
        ("energy_above_hull_eV_per_atom", (
            "e_hull", "energy above hull", "能量高于凸包", "凸包上方能量",
        )),
        ("formation_energy_per_atom_eV", ("形成能", "formation energy")),
        ("is_stable", ("稳定性", "是否稳定", "stability")),
        ("is_metal", ("金属性", "是否金属", "metallic")),
        ("density_g_cm3", ("密度", "density")),
        ("volume_A3", ("体积", "volume")),
        ("crystal_system", ("晶体体系", "晶系", "crystal system")),
        ("space_group_symbol", ("空间群", "space group")),
        ("ordering", ("磁性序", "magnetic ordering")),
        ("total_magnetization_muB", ("总磁矩", "磁矩", "magnetization")),
        ("bulk_modulus_gpa", ("体积模量", "bulk modulus")),
        ("shear_modulus_gpa", ("剪切模量", "shear modulus")),
    )
    lowered = str(text or "").casefold()
    return [
        prop
        for prop, aliases in terms
        if any(alias.casefold() in lowered for alias in aliases)
    ]


def _parse_elements(text: str) -> list[str]:
    from pymatgen.core import Element

    patterns = (
        r"(?:含|含有|包含|with\s+elements?)\s*[:：]?\s*"
        r"([A-Z][a-z]?(?:\s*(?:、|,|，|/|和|与|\+)\s*[A-Z][a-z]?)*)",
        r"(?:elements?|元素)\s*[:：]\s*"
        r"([A-Z][a-z]?(?:\s*(?:、|,|，|/|和|与|\+)\s*[A-Z][a-z]?)*)",
    )
    for pattern in patterns:
        match = re.search(pattern, text)
        if not match:
            continue
        output: list[str] = []
        for token in re.findall(r"[A-Z][a-z]?", match.group(1)):
            try:
                symbol = Element(token).symbol
            except ValueError:
                continue
            if symbol not in output:
                output.append(symbol)
        if output:
            return output
    return []


def _parse_chemsys(text: str) -> str | None:
    """Extract an explicitly named chemical system such as ``Li-Fe-P-O``.

    ``elements`` answers "contains these elements" while ``chemsys`` answers
    "within this chemical system".  Keeping the two contracts separate avoids
    silently widening a system-scoped screening request.
    """
    from pymatgen.core import Element

    element_list = r"[A-Z][a-z]?(?:\s*[-–—/,、，+]\s*[A-Z][a-z]?){1,}"
    patterns = (
        r"(?:化学体系|材料体系|组分体系|元素集合|chemical\s+system|"
        r"chemsys)\s*(?:为|是|[:：=]|of)?\s*(" + element_list + r")",
        r"(" + element_list + r")\s*(?:化学体系|材料体系|体系)",
    )
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if not match:
            continue
        values: list[str] = []
        for token in re.findall(r"[A-Z][a-z]?", match.group(1)):
            try:
                symbol = Element(token).symbol
            except ValueError:
                values = []
                break
            if symbol not in values:
                values.append(symbol)
        if len(values) >= 2:
            return "-".join(values)
    return None


def _parse_ranges(text: str) -> dict[str, float]:
    lower = text.lower()
    output: dict[str, float | int] = {}

    band_range = re.search(
        r"(?:带隙|band\s*gap|bandgap)\s*(?:在|介于|为|of)?\s*"
        r"([0-9]+(?:\.[0-9]+)?)\s*(?:-|~|～|–|—|到|至|to)\s*"
        r"([0-9]+(?:\.[0-9]+)?)",
        lower,
    )
    if band_range:
        output["band_gap_min"] = float(band_range.group(1))
        output["band_gap_max"] = float(band_range.group(2))
    else:
        band = r"(?:带隙|band\s*gap|bandgap)"
        upper = re.search(
            band + r"\s*(?:<=|≤|<|小于等于|小于|低于|不超过|max(?:imum)?)\s*"
            r"([0-9]+(?:\.[0-9]+)?)",
            lower,
        )
        lower_bound = re.search(
            band + r"\s*(?:>=|≥|>|大于等于|大于|高于|至少|min(?:imum)?)\s*"
            r"([0-9]+(?:\.[0-9]+)?)",
            lower,
        )
        exact = re.search(
            band + r"\s*(?:为|等于|=|is)\s*([0-9]+(?:\.[0-9]+)?)",
            lower,
        )
        if upper:
            output["band_gap_max"] = float(upper.group(1))
        elif lower_bound:
            output["band_gap_min"] = float(lower_bound.group(1))
        elif exact:
            output["band_gap_min"] = float(exact.group(1))
            output["band_gap_max"] = float(exact.group(1))

    hull_token = r"(?:energy\s+above\s+hull|e_hull|能量高于凸包|凸包上方能量)"
    hull_range = re.search(
        hull_token + r"[^0-9]{0,20}?([0-9]+(?:\.[0-9]+)?)\s*"
        r"(?:-|~|～|–|—|到|至)\s*([0-9]+(?:\.[0-9]+)?)",
        lower,
    )
    if hull_range:
        output["energy_above_hull_min"] = float(hull_range.group(1))
        output["energy_above_hull_max"] = float(hull_range.group(2))
    else:
        hull_upper = re.search(
            hull_token + r"[^0-9]{0,20}?(?:<=|≤|<|小于等于|小于|低于|不超过|max(?:imum)?)\s*"
            r"([0-9]+(?:\.[0-9]+)?)",
            lower,
        )
        hull_lower = re.search(
            hull_token + r"[^0-9]{0,20}?(?:>=|≥|>|大于等于|大于|高于|至少|min(?:imum)?)\s*"
            r"([0-9]+(?:\.[0-9]+)?)",
            lower,
        )
        if hull_upper:
            output["energy_above_hull_max"] = float(hull_upper.group(1))
        elif hull_lower:
            output["energy_above_hull_min"] = float(hull_lower.group(1))

    formation_token = r"(?:形成能|formation\s+energy)"
    formation_range = re.search(
        formation_token + r"[^0-9]{0,20}?(-?[0-9]+(?:\.[0-9]+)?)\s*"
        r"(?:-|~|～|–|—|到|至)\s*(-?[0-9]+(?:\.[0-9]+)?)",
        lower,
    )
    if formation_range:
        output["formation_energy_per_atom_min"] = float(formation_range.group(1))
        output["formation_energy_per_atom_max"] = float(formation_range.group(2))
    else:
        formation_upper = re.search(
            formation_token + r"[^0-9-]{0,20}?(?:<=|≤|<|小于等于|小于|低于|不超过|max(?:imum)?)\s*"
            r"(-?[0-9]+(?:\.[0-9]+)?)",
            lower,
        )
        formation_lower = re.search(
            formation_token + r"[^0-9-]{0,20}?(?:>=|≥|>|大于等于|大于|高于|至少|min(?:imum)?)\s*"
            r"(-?[0-9]+(?:\.[0-9]+)?)",
            lower,
        )
        if formation_upper:
            output["formation_energy_per_atom_max"] = float(formation_upper.group(1))
        elif formation_lower:
            output["formation_energy_per_atom_min"] = float(formation_lower.group(1))
    return output


def _parse_limit(text: str, default: int = 10) -> int:
    patterns = (
        r"前\s*([0-9]+)\s*(?:个|条|种)?",
        r"top\s*([0-9]+)",
        r"列\s*([0-9]+)\s*(?:个|条|种)",
        r"返回\s*([0-9]+)\s*(?:个|条|种)",
    )
    lowered = text.lower()
    for pattern in patterns:
        match = re.search(pattern, lowered)
        if match:
            return max(1, min(50, int(match.group(1))))
    return default


def plan_materials_project_request(question: str) -> dict[str, Any] | None:
    """Map a clear natural-language MP request to one deterministic tool call."""
    text = _current_text(question)
    if not text:
        return None
    lowered = text.lower()
    id_mentions = _mp_id_mentions(text)
    ids = _dedupe([value for value, _, _ in id_mentions])
    # 概念解释不应触发数据库查询；返回 None 后由普通问答链路回答。
    if _is_mp_id_concept_question(lowered) and not ids:
        return None
    formula_mentions = _formula_mentions(text)
    formulas = _dedupe([value for value, _, _ in formula_mentions])
    annotations = _mp_id_formula_annotations(text)
    mp_mentioned = any(
        token in lowered
        for token in ("materials project", "materials_project", "mp-api", "材料项目")
    )
    compare_intent = any(
        token in lowered
        for token in ("对比", "比较", "compare", " versus ", " vs ", "差异")
    )
    screen_intent = any(
        token in lowered
        for token in (
            "筛选", "筛一下", "找", "查找", "列出", "有哪些材料",
            "screen", "find materials", "list materials",
        )
    )
    property_keywords = (
        "带隙", "band gap", "bandgap", "形成能", "formation energy",
        "凸包", "e_hull", "energy above hull", "稳定", "stable",
        "密度", "density", "体积", "volume", "空间群", "space group",
        "晶体体系", "晶系", "crystal system", "磁性", "magnetic",
        "弹性模量", "bulk modulus", "剪切模量", "shear modulus",
        "mp-id", "材料信息", "materials info",
    )
    has_property_intent = any(token in lowered for token in property_keywords)

    if compare_intent and (ids or mp_mentioned or has_property_intent):
        identifiers = _comparison_identifiers(
            text,
            id_mentions,
            formula_mentions,
            annotations,
        )
        if len(identifiers) >= 2:
            args: dict[str, Any] = {"identifiers": identifiers[:10]}
            properties = _parse_compare_properties(text)
            if properties:
                args["properties"] = properties
            plan: dict[str, Any] = {
                "tool": "compare_materials",
                "args": args,
            }
            if annotations:
                plan["comparison_annotations"] = annotations
            return plan

    chemsys = _parse_chemsys(text)
    elements = [] if chemsys else _parse_elements(text)
    ranges = _parse_ranges(text)
    has_structured_criteria = bool(chemsys or elements or ranges)
    if screen_intent and has_structured_criteria and (
        mp_mentioned or chemsys or bool(ranges and elements)
    ):
        args: dict[str, Any] = {
            "limit": _parse_limit(text),
            "sort_by": "energy_above_hull",
            "descending": False,
        }
        if chemsys:
            args["chemsys"] = chemsys
        elif elements:
            args["elements"] = elements
        if ranges:
            args.update(ranges)
        if "最大" in lowered or "最高" in lowered or "highest" in lowered:
            if "带隙" in lowered or "band gap" in lowered or "bandgap" in lowered:
                args["sort_by"] = "band_gap"
                args["descending"] = True
            elif "形成能" in lowered or "formation energy" in lowered:
                args["sort_by"] = "formation_energy_per_atom"
                args["descending"] = True
            elif "密度" in lowered or "density" in lowered:
                args["sort_by"] = "density"
                args["descending"] = True
        elif "最小" in lowered or "最低" in lowered or "lowest" in lowered:
            if "带隙" in lowered or "band gap" in lowered or "bandgap" in lowered:
                args["sort_by"] = "band_gap"
            elif "形成能" in lowered or "formation energy" in lowered:
                args["sort_by"] = "formation_energy_per_atom"
            elif "密度" in lowered or "density" in lowered:
                args["sort_by"] = "density"
        if "非金属" in lowered or "non-metal" in lowered or "nonmetal" in lowered:
            args["is_metal"] = False
        elif "金属" in lowered and "非金属" not in lowered:
            args["is_metal"] = True
        if "只有稳定" in lowered or "仅稳定" in lowered or "stable only" in lowered:
            args["is_stable"] = True
        for token, value in (
            ("三斜", "triclinic"),
            ("单斜", "monoclinic"),
            ("正交", "orthorhombic"),
            ("四方", "tetragonal"),
            ("三方", "trigonal"),
            ("六方", "hexagonal"),
            ("立方", "cubic"),
        ):
            if token in text:
                args["crystal_system"] = value
                break
        return {"tool": "discover_materials", "args": args}

    if ids and (has_property_intent or mp_mentioned):
        return {
            "tool": "discover_materials",
            "args": {"material_id": ids[0]},
        }
    if formulas and has_property_intent:
        return {
            "tool": "discover_materials",
            "args": {"formula": formulas[0]},
        }
    return None


def _fmt(value: Any, digits: int = 8) -> str:
    if value is None:
        return "未提供"
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, (int, float)):
        numeric = float(value)
        if abs(numeric) < 1e-12:
            numeric = 0.0
        return f"{numeric:.{digits}g}"
    return str(value)


_PROPERTY_LABELS = {
    "formula": "化学式",
    "band_gap_eV": "带隙",
    "energy_above_hull_eV_per_atom": "e_hull",
    "formation_energy_per_atom_eV": "形成能",
    "is_stable": "稳定性",
    "is_metal": "金属性",
    "density_g_cm3": "密度",
    "volume_A3": "体积",
    "crystal_system": "晶系",
    "space_group_symbol": "空间群",
    "space_group_number": "空间群号",
    "ordering": "磁性序",
    "total_magnetization_muB": "磁矩",
    "bulk_modulus_gpa": "体积模量",
    "shear_modulus_gpa": "剪切模量",
}

def _source_line(data: dict[str, Any], tool: str) -> str:
    provenance = data.get("provenance") if isinstance(data.get("provenance"), dict) else {}
    source = str(provenance.get("source") or data.get("source") or "materials_project_rest_v2")
    label = "Materials Project REST v2" if source == "materials_project_rest_v2" else source
    version = provenance.get("api_version") or data.get("api_version") or "未知版本"
    cache = (
        "内存缓存"
        if provenance.get("cache_hit", data.get("cache_hit"))
        else "实时请求"
    )
    return (
        f"数据源：{label}（API {version}，{cache}）。"
        f"[来源: {tool}]"
    )


def _entry_line(index: int | None, item: dict[str, Any]) -> str:
    prefix = f"{index}. " if index is not None else "- "
    formula = item.get("formula") or "未知化学式"
    material_id = item.get("material_id") or "未知 ID"
    gap = _fmt(item.get("band_gap_eV"))
    hull = _fmt(item.get("energy_above_hull_eV_per_atom"))
    formation = _fmt(item.get("formation_energy_per_atom_eV"))
    stable_value = item.get("is_stable")
    stable = (
        "稳定"
        if stable_value is True
        else "非稳定"
        if stable_value is False
        else "稳定性未提供"
    )
    return (
        f"{prefix}{material_id} {formula}：带隙 {gap} eV；"
        f"e_hull {hull} eV/atom；形成能 {formation} eV/atom；{stable}"
    )


def _property_segment(prop: str, value: Any) -> str:
    if value is None:
        return f"{_PROPERTY_LABELS.get(prop, prop)}=未提供"
    if prop == "formula":
        return f"化学式={_fmt(value)}"
    if prop == "band_gap_eV":
        return f"带隙={_fmt(value)} eV"
    if prop == "energy_above_hull_eV_per_atom":
        return f"e_hull={_fmt(value)} eV/atom"
    if prop == "formation_energy_per_atom_eV":
        return f"形成能={_fmt(value)} eV/atom"
    if prop == "is_stable":
        return "稳定性=稳定" if value is True else "稳定性=非稳定"
    if prop == "is_metal":
        return "金属性=金属" if value is True else "金属性=非金属"
    if prop == "density_g_cm3":
        return f"密度={_fmt(value)} g/cm³"
    if prop == "volume_A3":
        return f"体积={_fmt(value)} Å³"
    if prop == "crystal_system":
        return f"晶系={_fmt(value)}"
    if prop == "space_group_symbol":
        return f"空间群={_fmt(value)}"
    if prop == "space_group_number":
        return f"空间群号={_fmt(value)}"
    if prop == "ordering":
        return f"磁性序={_fmt(value)}"
    if prop == "total_magnetization_muB":
        return f"磁矩={_fmt(value)} μB"
    if prop in {"bulk_modulus_gpa", "shear_modulus_gpa"}:
        label = "体积模量" if prop == "bulk_modulus_gpa" else "剪切模量"
        if isinstance(value, dict):
            preferred = value.get("vrh")
            if preferred is None:
                preferred = value.get("voigt", value.get("reuss"))
            return f"{label}={_fmt(preferred)} GPa"
        return f"{label}={_fmt(value)} GPa"
    return f"{prop}={_fmt(value)}"


def _range_condition(
    criteria: dict[str, Any],
    *,
    low_key: str,
    high_key: str,
    label: str,
    unit: str,
) -> str | None:
    low = criteria.get(low_key)
    high = criteria.get(high_key)
    if low is None and high is None:
        return None
    if low is not None and high is not None:
        return f"{label} {_fmt(low)}–{_fmt(high)} {unit}"
    if low is not None:
        return f"{label} ≥ {_fmt(low)} {unit}"
    return f"{label} ≤ {_fmt(high)} {unit}"


def _criteria_conditions(criteria: dict[str, Any]) -> list[str]:
    conditions: list[str] = []
    if criteria.get("elements"):
        conditions.append("含 " + "、".join(criteria["elements"]))
    if criteria.get("exclude_elements"):
        conditions.append("排除 " + "、".join(criteria["exclude_elements"]))
    if criteria.get("chemsys"):
        conditions.append("化学体系=" + str(criteria["chemsys"]))
    for kwargs in (
        {
            "low_key": "band_gap_min_eV",
            "high_key": "band_gap_max_eV",
            "label": "带隙",
            "unit": "eV",
        },
        {
            "low_key": "energy_above_hull_min_eV_per_atom",
            "high_key": "energy_above_hull_max_eV_per_atom",
            "label": "e_hull",
            "unit": "eV/atom",
        },
        {
            "low_key": "formation_energy_per_atom_min_eV",
            "high_key": "formation_energy_per_atom_max_eV",
            "label": "形成能",
            "unit": "eV/atom",
        },
    ):
        condition = _range_condition(criteria, **kwargs)
        if condition:
            conditions.append(condition)
    if criteria.get("is_stable") is True:
        conditions.append("仅稳定")
    elif criteria.get("is_stable") is False:
        conditions.append("非稳定")
    if criteria.get("is_metal") is True:
        conditions.append("金属")
    elif criteria.get("is_metal") is False:
        conditions.append("非金属")
    if criteria.get("crystal_system"):
        conditions.append("晶系=" + str(criteria["crystal_system"]))
    if criteria.get("nelements_min") is not None or criteria.get("nelements_max") is not None:
        low = criteria.get("nelements_min")
        high = criteria.get("nelements_max")
        if low is not None and high is not None:
            conditions.append(f"元素数 {_fmt(low)}–{_fmt(high)}")
        elif low is not None:
            conditions.append(f"元素数 ≥ {_fmt(low)}")
        else:
            conditions.append(f"元素数 ≤ {_fmt(high)}")
    return conditions


def _tradeoff_lines(tradeoffs: list[dict[str, Any]]) -> list[str]:
    segments: list[str] = []
    for item in tradeoffs:
        if item.get("kind") != "numeric" or int(item.get("present_count") or 0) < 2:
            continue
        label = str(item.get("label") or item.get("property") or "性质")
        unit = f" {item['unit']}" if item.get("unit") else ""
        min_ids = "、".join(str(value) for value in item.get("min_material_ids") or [])
        max_ids = "、".join(str(value) for value in item.get("max_material_ids") or [])
        segments.append(
            f"{label} {_fmt(item.get('min'))}（{min_ids}）–"
            f"{_fmt(item.get('max'))}（{max_ids}）{unit}"
        )
        if len(segments) >= 6:
            break
    return ["性质范围：" + "；".join(segments) + "。"] if segments else []


def _canonical_formula_label(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    try:
        from pymatgen.core import Composition

        return str(Composition(text).reduced_formula)
    except Exception:
        return text.casefold()


def _comparison_annotation_notes(
    rows: list[dict[str, Any]],
    annotations: list[dict[str, Any]] | None,
) -> list[str]:
    if not annotations:
        return []
    rows_by_identifier = {
        str(row.get("identifier") or "").casefold(): row
        for row in rows
        if isinstance(row, dict)
    }
    notes: list[str] = []
    for annotation in annotations:
        identifier = str(annotation.get("identifier") or "")
        annotated = str(annotation.get("annotated_formula") or "")
        row = rows_by_identifier.get(identifier.casefold())
        actual = str((row or {}).get("formula") or "")
        if not row or not actual:
            continue
        if _canonical_formula_label(annotated) == _canonical_formula_label(actual):
            continue
        notes.append(
            f"{identifier} 的括号标注为 {annotated}，但数据库实际化学式为 {actual}；"
            "本次仍按 mp-id 精确查询，括号内容未作为独立比较对象"
        )
    return notes


def _error_answer(tool: str, envelope: dict[str, Any]) -> str:
    result = envelope.get("result") or {}
    error = envelope.get("error") or {}
    code = str(error.get("code") or result.get("error") or "unknown_error")
    detail = str(error.get("detail") or result.get("detail") or "")
    messages = {
        "materials_project_not_configured": "Materials Project 未配置 API Key，本次未发起网络请求。",
        "materials_project_unauthorized": "Materials Project API Key 无效或已失效，请检查后轮换。",
        "materials_project_timeout": "Materials Project 请求超时，已完成有界重试。",
        "materials_project_network_error": "Materials Project 网络请求失败，已完成有界重试。",
        "materials_project_temporarily_unavailable": "Materials Project 暂时不可用（限流或服务端错误），已完成有界重试。",
        "materials_project_invalid_query": "Materials Project 查询条件无效。",
        "materials_project_invalid_formula": "化学式无法规范化，未发起 Materials Project 查询。",
        "materials_project_query_required": "缺少具体化学式、材料名或真实 mp-编号（如 mp-149）；mp-id 是编号字段名，不是可查询的条目。",
    }
    base = messages.get(code, f"Materials Project 操作失败：{detail or code}")
    if code not in messages and detail:
        base = f"Materials Project 操作失败：{detail}"
    return f"{base}[来源: {tool}]"


def format_materials_project_answer(
    tool: str,
    envelope: dict[str, Any],
    *,
    comparison_annotations: list[dict[str, Any]] | None = None,
) -> str:
    """Render a compact answer using only fields present in the tool envelope."""
    if envelope.get("status") == "error":
        return _error_answer(tool, envelope)
    data = envelope.get("result") or {}
    if data.get("error"):
        return _error_answer(tool, envelope)

    if tool == "discover_materials":
        mode = str(data.get("mode") or "screen")
        if mode == "lookup":
            profile = data.get("profile")
            criteria = data.get("criteria") or {}
            target = criteria.get("target") or "该条件"
            if not isinstance(profile, dict):
                return (
                    f"Materials Project 未找到 {target} 的条目。"
                    f"[来源: {tool}]"
                )
            symmetry = profile.get("space_group_symbol") or "未知"
            number = profile.get("space_group_number")
            space_group = (
                f"{symmetry}（#{number}）" if number is not None else symmetry
            )
            stable = profile.get("is_stable")
            stable_text = "稳定" if stable is True else "非稳定" if stable is False else "未提供"
            metal = profile.get("is_metal")
            metal_text = "金属" if metal is True else "非金属" if metal is False else "未提供"
            lines = [
                f"Materials Project 条目：{profile.get('material_id')}，"
                f"化学式 {profile.get('formula')}。",
                f"带隙：{_fmt(profile.get('band_gap_eV'))} eV；"
                f"能量高于凸包：{_fmt(profile.get('energy_above_hull_eV_per_atom'))} eV/atom；"
                f"每原子形成能：{_fmt(profile.get('formation_energy_per_atom_eV'))} eV/atom。",
                f"稳定性：{stable_text}；金属性：{metal_text}；"
                f"晶体体系：{profile.get('crystal_system') or '未提供'}；"
                f"空间群：{space_group}；"
                f"密度：{_fmt(profile.get('density_g_cm3'))} g/cm³。",
            ]
            polymorphs = data.get("polymorphs") or []
            if isinstance(polymorphs, list) and len(polymorphs) > 1:
                lines.append(
                    f"精确化学式共返回 {len(polymorphs)} 个条目，按 e_hull 升序："
                )
                lines.extend(
                    _entry_line(index, item)
                    for index, item in enumerate(polymorphs[:5], start=1)
                )
            lines.append(_source_line(data, tool))
            return "\n".join(lines)

        criteria = data.get("criteria") or {}
        candidates = data.get("candidates") or []
        conditions = _criteria_conditions(criteria)
        if not candidates:
            return (
                "Materials Project 未筛到满足条件的条目"
                + (f"（条件：{'；'.join(conditions)}）" if conditions else "")
                + f"。[来源: {tool}]"
            )
        order = str(data.get("sort_by")) + (
            " 降序" if data.get("descending") else " 升序"
        )
        lines = [
            f"筛选命中 {data.get('total_doc')} 条，返回 {len(candidates)} 条，按 {order} 排列"
            + (f"；条件：{'；'.join(conditions)}" if conditions else "")
            + "。"
        ]
        lines.extend(
            _entry_line(index, item)
            for index, item in enumerate(candidates[:10], start=1)
        )
        lines.append(_source_line(data, tool))
        return "\n".join(lines)

    if tool == "compare_materials":
        matrix = data.get("matrix") or []
        properties = data.get("properties") or []
        lines = [
            f"Materials Project 多材料对比（{data.get('found_count')}/"
            f"{data.get('requested_count')} 条命中）："
        ]
        for row in matrix:
            if not row.get("found"):
                lines.append(f"- {row.get('identifier')}：未找到")
                continue
            segments = [
                _property_segment(prop, row.get(prop))
                for prop in properties
            ]
            formula = row.get("formula") or ""
            lines.append(
                f"- {row.get('identifier')}"
                + (f"（{formula}）" if formula else "")
                + "：" + "；".join(segments)
            )
        annotation_notes = _comparison_annotation_notes(
            matrix,
            comparison_annotations,
        )
        if annotation_notes:
            lines.append("实体标注核对：" + "；".join(annotation_notes) + "。")
        duplicate_ids: dict[str, list[str]] = {}
        for row in matrix:
            if not isinstance(row, dict) or not row.get("found"):
                continue
            material_id = str(row.get("material_id") or "")
            identifier = str(row.get("identifier") or "")
            if material_id and identifier:
                duplicate_ids.setdefault(material_id, []).append(identifier)
        duplicate_notes = [
            f"{material_id} 被 {', '.join(labels)} 重复解析"
            for material_id, labels in duplicate_ids.items()
            if len(labels) > 1
        ]
        if duplicate_notes:
            lines.append("解析去重提示：" + "；".join(duplicate_notes) + "。")
        lines.extend(_tradeoff_lines(data.get("tradeoffs") or []))
        lines.append(_source_line(data, tool))
        return "\n".join(lines)

    data_text = ", ".join(sorted(data.keys()))
    return f"Materials Project 工具已返回结果：{data_text}[来源: {tool}]"


__all__ = [
    "format_materials_project_answer",
    "plan_materials_project_request",
]
