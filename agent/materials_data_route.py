"""Deterministic routing for the local MP/JARVIS/Starrydata2 data service."""
from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from .materials_project_route import extract_formula_mentions


_JVASP_RE = re.compile(
    r"(?<![A-Za-z0-9])(jvasp-[A-Za-z0-9]+)(?![A-Za-z0-9])",
    flags=re.IGNORECASE,
)
_MP_ID_RE = re.compile(
    r"(?<![A-Za-z0-9])(mp-[A-Za-z0-9]+)(?![A-Za-z0-9])",
    flags=re.IGNORECASE,
)
_DOI_RE = re.compile(r"(?<![A-Za-z0-9])(10\.\d{4,9}/[^\s，。；;]+)")
_PIPE_COMPOSITION_RE = re.compile(
    r"(?<![A-Za-z0-9])([A-Z][a-z]?(?:\|[A-Za-z0-9().+-]+)+)(?![A-Za-z0-9])"
)
_STARRY_SAMPLE_KEY_RE = re.compile(
    r"(?<![A-Za-z0-9])(\d{1,10}:\d{1,12})(?![A-Za-z0-9])"
)
_STARRY_PREFIX_RE = re.compile(
    r"(?<![A-Za-z0-9])(starrydata2:[^\s，。；;]+)",
    flags=re.IGNORECASE,
)
_LOCAL_MARKERS = (
    "本地材料数据库",
    "本地数据",
    "本地查询",
    "materials_data_service",
    "material data service",
    "materials data service",
    "跨库",
    "cross-source",
    "cross source",
    "local materials",
    "local mp",
    "本地 mp",
    "本地mp",
)
_STRUCTURE_TERMS = (
    "晶体结构",
    "结构信息",
    "晶胞参数",
    "晶格参数",
    "crystal structure",
    "lattice parameters",
    "unit cell",
)
_GENERIC_PROPERTY_TERMS = ("性质", "属性", "properties", "property")
_JARVIS_PROPERTY_ALIASES: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (("optb88vdw", "optb88"), ("optb88vdw_bandgap",)),
    (("mbj", "mbj_bandgap"), ("mbj_bandgap",)),
    (("hse", "hse_gap"), ("hse_gap",)),
    (("带隙", "band gap", "bandgap"), (
        "optb88vdw_bandgap",
        "mbj_bandgap",
        "hse_gap",
    )),
    (("形成能", "formation energy"), ("formation_energy_peratom",)),
    (("e_hull", "ehull", "凸包", "energy above hull"), ("ehull",)),
    (("密度", "density"), ("density",)),
    (("体积模量", "bulk modulus"), ("bulk_modulus_kv",)),
    (("剪切模量", "shear modulus"), ("shear_modulus_gv",)),
    (("slme",), ("slme",)),
    (("spillage",), ("spillage",)),
    (("encut",), ("encut",)),
    (("磁矩", "magnetization", "magmom"), ("magmom_oszicar",)),
    (("原子数", "number of atoms", "nat"), ("nat",)),
)
_MP_PROPERTY_ALIASES: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (("带隙", "band gap", "bandgap"), ("band_gap",)),
    (("e_hull", "energy above hull", "凸包", "能量高于凸包"), (
        "energy_above_hull",
    )),
    (("形成能", "formation energy"), ("formation_energy_per_atom",)),
    (("密度", "density"), ("density",)),
    (("体积", "volume"), ("volume",)),
    (("总磁矩", "磁矩", "magnetization"), ("total_magnetization",)),
    (("位点数", "原子数", "num sites", "num_sites"), ("num_sites",)),
    (("稳定性", "是否稳定", "stable"), ("is_stable",)),
    (("金属性", "是否金属", "metallic", "is metal"), ("is_metal",)),
)
_JARVIS_ALL_PROPERTIES = tuple(
    name for _, names in _JARVIS_PROPERTY_ALIASES for name in names
)
_MP_ALL_PROPERTIES = tuple(
    name for _, names in _MP_PROPERTY_ALIASES for name in names
)
_STARRY_PROPERTY_ALIASES: tuple[tuple[tuple[str, ...], str], ...] = (
    (("放电容量", "discharge capacity"), "Discharge capacity"),
    (("充电容量", "charge capacity"), "Charge capacity"),
    (("电压", "voltage"), "Voltage"),
    (("倍率", "c rate", "c-rate", "rate capability"), "C rate"),
    (("库仑效率", "coulombic efficiency"), "Coulombic efficiency"),
)
_CURVE_TERMS = (
    "曲线",
    "curve",
    "充放电",
    "容量",
    "电压",
    "循环",
    "capacity",
    "voltage",
    "cycle",
)
_STARRY_METADATA_TERMS = (
    "元数据",
    "样品信息",
    "样品元数据",
    "实验条件",
    "sample metadata",
    "metadata",
    "experimental conditions",
)


def _current_text(question: str) -> str:
    return str(question or "").rsplit("当前问题：", 1)[-1].strip()


def _dedupe(values: list[str]) -> list[str]:
    result: list[str] = []
    for value in values:
        text = str(value or "").strip()
        if text and text not in result:
            result.append(text)
    return result


def _contains_term(text: str, terms: tuple[str, ...]) -> bool:
    lowered = text.casefold()
    return any(term.casefold() in lowered for term in terms)


def _parse_limit(text: str, default: int = 10) -> int:
    patterns = (
        r"(?:前|返回|列出|最多|取)\s*(\d+)\s*(?:个|条|项|种)?",
        r"top\s*(\d+)",
        r"limit\s*[:=]?\s*(\d+)",
    )
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return max(1, min(500, int(match.group(1))))
    return default


def _has_local_marker(text: str) -> bool:
    if _contains_term(text, _LOCAL_MARKERS):
        return True
    return bool(
        re.search(
            r"本地\s*(?:mp|materials\s*project|材料数据库|数据服务)",
            text,
            flags=re.IGNORECASE,
        )
    )


def _detect_sources(text: str) -> list[str]:
    lowered = text.casefold()
    local_marker = _has_local_marker(text)
    sources: list[str] = []
    has_jarvis = bool(_JVASP_RE.search(text)) or "jarvis" in lowered
    has_starry = bool(_STARRY_PREFIX_RE.search(text)) or "starrydata" in lowered
    mp_token = bool(_MP_ID_RE.search(text)) or bool(
        re.search(r"(?<![A-Za-z0-9])mp(?![A-Za-z0-9])", text, flags=re.IGNORECASE)
    )
    has_mp = mp_token or "materials project" in lowered or "materials_project" in lowered

    if has_jarvis:
        sources.append("jarvis")
    if has_starry:
        sources.append("starrydata2")
    if has_mp and (local_marker or has_jarvis or has_starry):
        sources.insert(0, "materials_project")
    if local_marker and not sources:
        sources.extend(("materials_project", "jarvis", "starrydata2"))
    return _dedupe(sources)


def _parse_properties(
    text: str,
    sources: list[str],
    *,
    generic_all: bool = True,
) -> list[str] | None:
    lowered = text.casefold()
    properties: list[str] = []
    explicit_jarvis_functional = any(
        token in lowered for token in ("optb88", "mbj", "hse")
    )
    if "materials_project" in sources or len(sources) > 1:
        for aliases, names in _MP_PROPERTY_ALIASES:
            if any(alias in lowered for alias in aliases):
                properties.extend(names)
    if "jarvis" in sources or len(sources) > 1:
        for aliases, names in _JARVIS_PROPERTY_ALIASES:
            if not any(alias in lowered for alias in aliases):
                continue
            if aliases[0] == "带隙" and explicit_jarvis_functional:
                continue
            properties.extend(names)
    properties = _dedupe(properties)
    if properties:
        return properties
    if generic_all and _contains_term(text, _GENERIC_PROPERTY_TERMS):
        if sources == ["jarvis"]:
            return list(dict.fromkeys(_JARVIS_ALL_PROPERTIES))
        if sources == ["materials_project"]:
            return list(dict.fromkeys(_MP_ALL_PROPERTIES))
    return None


def _parse_starry_property(text: str) -> str | None:
    lowered = text.casefold()
    for aliases, value in _STARRY_PROPERTY_ALIASES:
        if any(alias in lowered for alias in aliases):
            return value
    return None


def _formula_identifier(text: str) -> str | None:
    mentions = extract_formula_mentions(text)
    if not mentions:
        return None
    return str(mentions[0][0])


def _generic_identifier(text: str) -> tuple[str, str | None] | None:
    jvasp = _JVASP_RE.search(text)
    if jvasp:
        return "JVASP-" + jvasp.group(1).split("-", 1)[1], None
    mp_id = _MP_ID_RE.search(text)
    if mp_id:
        return "mp-" + mp_id.group(1).split("-", 1)[1], None
    starry = _STARRY_PREFIX_RE.search(text)
    if starry:
        return starry.group(1), None
    sample_key = _STARRY_SAMPLE_KEY_RE.search(text)
    if sample_key:
        return sample_key.group(1), None
    pipe_composition = _PIPE_COMPOSITION_RE.search(text)
    if pipe_composition:
        return pipe_composition.group(1), None
    return None


def _starry_selector(text: str) -> dict[str, Any] | None:
    doi = _DOI_RE.search(text)
    if doi:
        return {"doi": doi.group(1).rstrip(".,;；。")}
    prefix = _STARRY_PREFIX_RE.search(text)
    if prefix:
        return {"material": prefix.group(1)}
    sample_key = _STARRY_SAMPLE_KEY_RE.search(text)
    if sample_key:
        return {"material": sample_key.group(1)}
    for pattern in (
        r"(?<![A-Za-z])sid(?![A-Za-z])\s*(?:[:：=#]|编号)?\s*([A-Za-z0-9_.-]+)",
        r"论文(?:编号|sid)?\s*(?:[:：=#]|编号)?\s*(?:sid\s*)?([A-Za-z0-9_.-]+)",
        r"paper(?:_id)?\s*(?:[:：=#]|编号)?\s*(?:sid\s*)?([A-Za-z0-9_.-]+)",
    ):
        paper_match = re.search(pattern, text, flags=re.IGNORECASE)
        if not paper_match:
            continue
        value = paper_match.group(1).strip(".,;；。")
        if value and value.casefold() not in {
            "curve", "curves", "data", "metadata", "properties", "property",
            "sid", "doi", "paper", "曲线", "数据", "性质", "元数据",
        }:
            return {"paper": value}
    sample_match = re.search(
        r"(?:sample[_ ]?id|sample|样品(?:编号|名|名称)?)"
        r"\s*(?:[:：=#]|编号)?\s*([A-Za-z0-9_.|+-]+)",
        text,
        flags=re.IGNORECASE,
    )
    if sample_match:
        value = sample_match.group(1).strip(".,;；。")
        if value and value.casefold() not in {
            "curve", "curves", "data", "metadata", "properties", "property",
            "曲线", "数据", "性质", "元数据",
        }:
            return {"material": value}
    pipe_composition = _PIPE_COMPOSITION_RE.search(text)
    if pipe_composition:
        return {"material": pipe_composition.group(1)}
    formula = _formula_identifier(text)
    if formula:
        return {"material": formula}
    return None


def plan_materials_data_request(question: str) -> dict[str, Any] | None:
    """Map an explicit local-data request to one deterministic MCP tool call."""
    text = _current_text(question)
    if not text:
        return None
    sources = _detect_sources(text)
    if not sources:
        return None

    # JARVIS and Starrydata2 are explicitly named, so they are actionable even
    # without a separate "local" marker.  Plain online Materials Project
    # requests remain on the existing discover_materials/compare_materials path.
    explicit_local_source = (
        "jarvis" in sources
        or "starrydata2" in sources
        or (_has_local_marker(text) and "materials_project" in sources)
        or len(sources) > 1
    )
    if not explicit_local_source:
        return None

    structure_requested = _contains_term(text, _STRUCTURE_TERMS)
    limit = _parse_limit(text)

    if sources == ["starrydata2"]:
        selector = _starry_selector(text)
        if not selector:
            return None
        metadata_only = (
            _contains_term(text, _STARRY_METADATA_TERMS)
            and not _contains_term(text, _CURVE_TERMS)
        )
        if metadata_only:
            identifier = (
                f"doi:{selector['doi']}"
                if selector.get("doi")
                else f"sid:{selector['paper']}"
                if selector.get("paper")
                else str(selector.get("material") or "")
            )
            return {
                "tool": "query_materials_data",
                "args": {
                    "identifier": identifier,
                    "operation": "query_material",
                    "sources": ["starrydata2"],
                    "limit": limit,
                },
                "source": "starrydata2",
            }
        args: dict[str, Any] = {**selector, "limit": limit}
        property_name = _parse_starry_property(text)
        if property_name:
            args["property_name"] = property_name
        return {
            "tool": "query_starrydata2_curves",
            "args": args,
            "source": "starrydata2",
        }

    identifier = None
    generic = _generic_identifier(text)
    if generic:
        identifier = generic[0]
    if not identifier:
        identifier = _formula_identifier(text)
    if not identifier:
        return None

    if structure_requested:
        source = sources[0] if len(sources) == 1 else None
        if source is None:
            if identifier.upper().startswith("JVASP-"):
                source = "jarvis"
            elif identifier.lower().startswith("mp-"):
                source = "materials_project"
            else:
                return None
        args = {
            "identifier": identifier,
            "operation": "get_crystal_structure",
            "source": source,
            "limit": limit,
        }
        return {
            "tool": "query_materials_data",
            "args": args,
            "source": source,
        }

    properties = _parse_properties(text, sources)
    if sources == ["jarvis"] and properties is not None:
        return {
            "tool": "query_jarvis_material",
            "args": {
                "identifier": identifier,
                "properties": properties,
                "limit": limit,
            },
            "source": "jarvis",
        }
    if sources == ["jarvis"]:
        return {
            "tool": "query_jarvis_material",
            "args": {"identifier": identifier, "limit": limit},
            "source": "jarvis",
        }

    operation = "get_material_properties" if properties else "query_material"
    args = {
        "identifier": identifier,
        "operation": operation,
        "sources": sources,
        "limit": limit,
    }
    if properties:
        args["properties"] = properties
    return {
        "tool": "query_materials_data",
        "args": args,
        "source": "+".join(sources),
    }


def _fmt(value: Any) -> str:
    if value is None:
        return "未提供"
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, (int, float)):
        numeric = float(value)
        if abs(numeric) < 1e-12:
            numeric = 0.0
        return f"{numeric:.8g}"
    text = str(value).strip()
    return text or "未提供"


def _truncate(value: Any, size: int = 180) -> str:
    text = str(value or "").strip()
    if len(text) <= size:
        return text
    return text[: size - 3].rstrip() + "..."


def _property_label(property_name: str) -> str:
    labels = {
        "band_gap": "带隙",
        "energy_above_hull": "能量高于凸包",
        "formation_energy_per_atom": "每原子形成能",
        "density": "密度",
        "volume": "体积",
        "total_magnetization": "总磁矩",
        "num_sites": "位点数",
        "is_stable": "稳定性",
        "is_metal": "金属性",
        "optb88vdw_bandgap": "OptB88vdW 带隙",
        "mbj_bandgap": "mBJ 带隙",
        "hse_gap": "HSE 带隙",
        "formation_energy_peratom": "每原子形成能",
        "bulk_modulus_kv": "体积模量",
        "shear_modulus_gv": "剪切模量",
        "slme": "SLME",
        "spillage": "Spillage",
        "encut": "截断能",
        "magmom_oszicar": "OSZICAR 磁矩",
        "nat": "原子数",
        "ehull": "能量高于凸包",
    }
    label = labels.get(property_name)
    return f"{label}（{property_name}）" if label else property_name


def _record_formula(record: dict[str, Any]) -> str | None:
    details = record.get("details") if isinstance(record.get("details"), Mapping) else {}
    for key in ("formula", "composition"):
        value = details.get(key)
        if value:
            return str(value)
    return None


def _source_version_line(records: list[dict[str, Any]]) -> str:
    versions: list[str] = []
    for record in records:
        version = str(record.get("source_version") or "").strip()
        if version:
            label = f"{record.get('source')}: {_truncate(version)}"
            if label not in versions:
                versions.append(label)
    return "；".join(versions) if versions else "未提供版本"


def _warning_block(warnings: list[Any], *, limit: int = 8) -> list[str]:
    unique = _dedupe([str(item) for item in warnings if str(item).strip()])
    if not unique:
        return []
    visible = unique[:limit]
    suffix = f"；另有 {len(unique) - limit} 项告警" if len(unique) > limit else ""
    return ["限制与告警：" + "；".join(visible) + suffix]


def _format_query_records(records: list[dict[str, Any]]) -> list[str]:
    lines: list[str] = []
    for record in records:
        source = str(record.get("source") or "未知来源")
        material_id = str(record.get("material_id") or "未知 ID")
        formula = _record_formula(record)
        details = record.get("details") if isinstance(record.get("details"), Mapping) else {}
        parts = [f"- [{source}] {material_id}"]
        if formula:
            parts.append(f"化学式/组成={formula}")
        if record.get("calculation_method"):
            parts.append(f"计算方法={record.get('calculation_method')}")
        if details.get("reference"):
            parts.append(f"MP 参考={details.get('reference')}")
        if details.get("crystal_system"):
            parts.append(f"晶系={details.get('crystal_system')}")
        if details.get("space_group_symbol"):
            parts.append(f"空间群={details.get('space_group_symbol')}")
        if details.get("paper") and isinstance(details.get("paper"), Mapping):
            paper = details["paper"]
            if paper.get("DOI"):
                parts.append(f"DOI={paper.get('DOI')}")
            if paper.get("title"):
                parts.append(f"论文={_truncate(paper.get('title'), 80)}")
        if record.get("experimental_conditions"):
            parts.append("实验条件已保留")
        lines.append("；".join(parts))
        if details.get("sample_name"):
            lines.append(f"  样品名：{details.get('sample_name')}")
        if details.get("composition_details"):
            lines.append(f"  组成说明：{_truncate(details.get('composition_details'), 120)}")
    return lines


def _format_property_records(records: list[dict[str, Any]]) -> list[str]:
    lines: list[str] = []
    for record in records:
        source = str(record.get("source") or "未知来源")
        material_id = str(record.get("material_id") or "未知 ID")
        property_name = str(record.get("property") or "未命名性质")
        value = record.get("value")
        unit = str(record.get("unit") or "").strip()
        if unit == "pending_review":
            value_text = "未提供（单位语义待审）"
        else:
            value_text = _fmt(value) + (f" {unit}" if unit and unit != "dimensionless" else "")
        parts = [f"- [{source}] {material_id}：{_property_label(property_name)}={value_text}"]
        if record.get("calculation_method"):
            parts.append(f"方法={record.get('calculation_method')}")
        warnings = [str(item) for item in record.get("warnings") or []]
        if warnings:
            parts.append("告警=" + ",".join(warnings[:3]))
        lines.append("；".join(parts))
    return lines


def _format_structure_records(records: list[dict[str, Any]]) -> list[str]:
    lines: list[str] = []
    for record in records:
        source = str(record.get("source") or "未知来源")
        material_id = str(record.get("material_id") or "未知 ID")
        structure = record.get("structure")
        if not isinstance(structure, Mapping):
            lines.append(f"- [{source}] {material_id}：未提供可用晶体结构")
            continue
        lattice = structure.get("lattice_parameters")
        sites = structure.get("sites")
        details: list[str] = []
        if isinstance(lattice, Mapping):
            if lattice.get("abc"):
                details.append(f"abc={lattice.get('abc')}")
            if lattice.get("angles"):
                details.append(f"angles={lattice.get('angles')}")
        elif structure.get("lattice"):
            details.append("包含晶格对象")
        if isinstance(sites, list):
            details.append(f"位点数={len(sites)}")
        if structure.get("coordinate_mode"):
            details.append(f"坐标模式={structure.get('coordinate_mode')}")
        if not details:
            details.append(f"结构字段={','.join(sorted(str(key) for key in structure.keys()))}")
        lines.append(f"- [{source}] {material_id}：" + "；".join(details))
    return lines


def _format_curve_records(records: list[dict[str, Any]]) -> list[str]:
    lines: list[str] = []
    for index, record in enumerate(records, start=1):
        details = record.get("details") if isinstance(record.get("details"), Mapping) else {}
        axes = details.get("axes") if isinstance(details.get("axes"), Mapping) else {}
        x_axis = axes.get("x") if isinstance(axes.get("x"), Mapping) else {}
        y_axis = axes.get("y") if isinstance(axes.get("y"), Mapping) else {}
        parts = [
            f"{index}. 曲线 {details.get('curve_id') or record.get('material_id')}",
            f"x={x_axis.get('name') or '未命名'} ({x_axis.get('unit') or '无单位'})",
            f"y={y_axis.get('name') or record.get('property') or '未命名'} ({y_axis.get('unit') or '无单位'})",
            f"点数={details.get('point_count')}",
        ]
        paper = details.get("paper") if isinstance(details.get("paper"), Mapping) else {}
        if paper.get("DOI"):
            parts.append(f"DOI={paper.get('DOI')}")
        if paper.get("title"):
            parts.append(f"论文={_truncate(paper.get('title'), 80)}")
        lines.append("；".join(parts))
        warnings = [str(item) for item in record.get("warnings") or []]
        if warnings:
            lines.append("   告警：" + "；".join(warnings[:4]))
    return lines


def _error_answer(tool: str, envelope: dict[str, Any]) -> str:
    error = envelope.get("error") if isinstance(envelope.get("error"), Mapping) else {}
    result = envelope.get("result") if isinstance(envelope.get("result"), Mapping) else {}
    code = str(error.get("code") or result.get("error_code") or "unknown_error")
    detail = str(error.get("detail") or result.get("error") or "").strip()
    if code == "materials_data_access_blocked":
        return (
            "本地材料数据访问被共享 Registry 策略拒绝：当前来源尚未同时满足"
            "许可核验和服务暴露授权。本次未绕过门禁，也未静默回退到在线数据库、"
            "本地 CIF 或通用模型。"
            f"[来源: {tool}]"
        )
    if code == "materials_data_not_found":
        return (
            "本地已审计数据中未找到匹配材料或实验曲线。该结果只表示当前数据源与"
            f"检索条件下无命中，不代表材料本身不存在。[来源: {tool}]"
        )
    messages = {
        "invalid_access_mode": "材料数据服务访问模式配置无效，已按 fail-closed 原则终止查询。",
        "invalid_material_query": "缺少有效的材料、样品、论文或 DOI 标识。",
        "invalid_limit": "返回条数参数超出允许范围。",
        "invalid_operation": "统一材料数据工具不支持该操作。",
        "unsupported_source": "请求的材料数据源不在当前服务支持范围内。",
        "multiple_sources_for_structure": "晶体结构查询需要明确指定一个数据源。",
        "ambiguous_starrydata2_query": "Starrydata2 查询只能同时选择一个材料、论文或 DOI 条件。",
    }
    base = messages.get(code, f"材料数据工具执行失败：{detail or code}")
    return f"{base}[来源: {tool}]"


def format_materials_data_answer(tool: str, envelope: dict[str, Any]) -> str:
    """Render a concise, evidence-only answer from a materials data tool result."""
    if str(envelope.get("status") or "").lower() == "error":
        return _error_answer(tool, envelope)
    data = envelope.get("result") if isinstance(envelope.get("result"), Mapping) else {}
    if not data:
        return f"材料数据工具未返回可展示内容。[来源: {tool}]"
    records = [item for item in data.get("records") or [] if isinstance(item, dict)]
    query = data.get("query") if isinstance(data.get("query"), Mapping) else {}
    operation = str(query.get("operation") or "")
    access_mode = str(data.get("access_mode") or "unknown")

    if not records:
        return (
            "本地材料数据服务未返回记录。该结果不等同于材料不存在，"
            f"也不构成实验或计算结论。[来源: {tool}]"
        )

    source_names = _dedupe([str(item.get("source") or "") for item in records])
    lines = [
        f"本地材料数据查询结果（来源：{'、'.join(source_names) or '未标注'}；"
        f"访问模式：{access_mode}）。"
    ]
    if operation == "get_crystal_structure" or any(
        item.get("property") == "structure" for item in records
    ):
        lines.extend(_format_structure_records(records))
    elif any((item.get("details") or {}).get("axes") for item in records):
        lines.extend(_format_curve_records(records))
    elif operation == "get_material_properties" or any(
        item.get("property") not in {None, "structure"} for item in records
    ):
        lines.extend(_format_property_records(records))
    else:
        lines.extend(_format_query_records(records))

    lines.append("数据版本：" + _source_version_line(records) + "。")
    warnings: list[str] = []
    if access_mode == "local_audit":
        warnings.append("local_audit_only：仅用于本地隔离审计，非生产服务暴露授权")
    warnings.extend(str(item) for item in data.get("warnings") or [])
    lines.extend(_warning_block(warnings))
    if any((item.get("details") or {}).get("axes") for item in records):
        lines.append(
            "实验曲线保留原始 x/y 点、轴名称和单位；未自动做单位转换、寻峰拟合或"
            "单值指标折算。"
        )
    lines.append(f"[来源: {tool}]")
    return "\n".join(lines)


__all__ = [
    "format_materials_data_answer",
    "plan_materials_data_request",
]
