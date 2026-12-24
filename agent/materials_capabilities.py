"""High-level materials workflows backed by the local Materials Project provider.

# ##20261219 qing.zhou [PROJECT-ONLY] [CAPABILITY-LAYER]
# Materials Project is an internal data source, not a separate public MCP
# endpoint. This module turns provider reads into two research-facing
# capabilities: material lookup/screening and deterministic comparison.
# Scientific results that are not computed are never filled speculatively.
"""
from __future__ import annotations

import math
import re
from typing import Any

from . import materials_project as provider


_PROPERTY_LABELS = {
    "formula": "化学式",
    "band_gap_eV": "带隙",
    "energy_above_hull_eV_per_atom": "能量高于凸包",
    "formation_energy_per_atom_eV": "每原子形成能",
    "is_stable": "热力学稳定",
    "is_metal": "金属性",
    "density_g_cm3": "密度",
    "volume_A3": "体积",
    "crystal_system": "晶系",
    "space_group_symbol": "空间群",
    "space_group_number": "空间群编号",
    "ordering": "磁有序",
    "total_magnetization_muB": "总磁矩",
    "bulk_modulus_gpa": "体积模量",
    "shear_modulus_gpa": "剪切模量",
}

def _has_value(value: Any) -> bool:
    return value is not None and value != [] and value != ""


def _validation_error(code: str, message: str) -> dict[str, Any]:
    return provider.MaterialsProjectError(code, message).to_payload()


def _compact_criteria(criteria: dict[str, Any] | None) -> dict[str, Any]:
    return {
        str(key): value
        for key, value in (criteria or {}).items()
        if _has_value(value)
    }


def _provenance(
    raw: dict[str, Any],
    envelope: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "source": raw.get("source")
        or (envelope or {}).get("source")
        or "materials_project_rest_v2",
        "api_version": raw.get("api_version"),
        "retrieved_at": raw.get("retrieved_at"),
        "cache_hit": bool(raw.get("cache_hit")),
    }


def _decision_summary(
    headline: str,
    *,
    selection_rule: str,
    key_points: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "headline": headline,
        "key_points": key_points or [],
        "selection_rule": selection_rule,
    }


def _fmt_value(value: Any) -> str:
    if value is None:
        return "未提供"
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, (int, float)):
        numeric = float(value)
        if math.isfinite(numeric):
            if abs(numeric) < 1e-12:
                numeric = 0.0
            return f"{numeric:.8g}"
    return str(value)


def _lookup_headline(profile: dict[str, Any] | None, target: str) -> str:
    if not profile:
        return f"Materials Project 未找到 {target} 的条目。"
    material_id = profile.get("material_id") or "未知 ID"
    formula = profile.get("formula") or "未知化学式"
    stable = profile.get("is_stable")
    stability = "稳定" if stable is True else "非稳定" if stable is False else "未提供"
    return (
        f"{material_id} {formula}：带隙 {_fmt_value(profile.get('band_gap_eV'))} eV；"
        f"e_hull {_fmt_value(profile.get('energy_above_hull_eV_per_atom'))} eV/atom；"
        f"形成能 {_fmt_value(profile.get('formation_energy_per_atom_eV'))} eV/atom；"
        f"{stability}。"
    )


def discover_materials(
    material_id: str | None = None,
    formula: str | None = None,
    elements: list[str] | None = None,
    exclude_elements: list[str] | None = None,
    chemsys: str | None = None,
    band_gap_min: float | None = None,
    band_gap_max: float | None = None,
    energy_above_hull_min: float | None = None,
    energy_above_hull_max: float | None = None,
    formation_energy_per_atom_min: float | None = None,
    formation_energy_per_atom_max: float | None = None,
    is_stable: bool | None = None,
    is_metal: bool | None = None,
    crystal_system: str | None = None,
    nelements_min: int | None = None,
    nelements_max: int | None = None,
    sort_by: str = "energy_above_hull",
    descending: bool = False,
    limit: int = 10,
) -> dict[str, Any]:
    """Return a single material profile or rank candidates under explicit criteria.

    Providing ``material_id`` or ``formula`` selects lookup mode. Otherwise the
    tool runs screening mode. The two modes are deliberately exclusive so a
    target lookup can never silently ignore screening constraints.
    """
    if material_id and formula:
        return _validation_error(
            "materials_lookup_ambiguous",
            "material_id 与 formula 只能提供一个",
        )

    # ##20261219 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # `mp-id`/`mp id` 是 Materials Project 编号字段的概念名，不是真实条目。
    # 小模型把概念词当作 material_id 调用时，应明确要求提供具体编号，不能
    # 发起空查询后回答“未找到 mp-id 的条目”。
    if material_id is not None:
        raw_material_id = str(material_id).strip()
        normalized_id = re.sub(r"[^a-z0-9]+", "-", raw_material_id.lower()).strip("-")
        concept_tokens = {
            "",
            "mp-id",
            "mp-ids",
            "mp-id-concept",
            "material-id",
            "material-identifier",
            "id",
        }
        valid_id = bool(
            re.fullmatch(r"mp-[a-z0-9]*\d[a-z0-9]*", raw_material_id, re.IGNORECASE)
        )
        if normalized_id in concept_tokens or not valid_id:
            return _validation_error(
                "materials_project_query_required",
                "material_id 需要是真实的 Materials Project 编号（如 mp-149）；"
                "mp-id 只是编号字段名，请补具体材料编号或化学式",
            )

    screen_values = {
        "elements": elements,
        "exclude_elements": exclude_elements,
        "chemsys": chemsys,
        "band_gap_min": band_gap_min,
        "band_gap_max": band_gap_max,
        "energy_above_hull_min": energy_above_hull_min,
        "energy_above_hull_max": energy_above_hull_max,
        "formation_energy_per_atom_min": formation_energy_per_atom_min,
        "formation_energy_per_atom_max": formation_energy_per_atom_max,
        "is_stable": is_stable,
        "is_metal": is_metal,
        "crystal_system": crystal_system,
        "nelements_min": nelements_min,
        "nelements_max": nelements_max,
    }
    lookup_target = str(material_id or formula or "").strip()
    if lookup_target and any(_has_value(value) for value in screen_values.values()):
        return _validation_error(
            "materials_query_mode_conflict",
            "单材料档案查询与条件筛选不能同时使用；请选择 material_id/formula，或只提供筛选条件",
        )
    if not lookup_target and not any(
        _has_value(value) for value in screen_values.values()
    ):
        return _validation_error(
            "materials_project_query_required",
            "缺少化学式、具体 mp-id 或筛选条件；概念问题不会查询数据库",
        )

    page_limit = max(1, min(50, int(limit or 10)))
    if lookup_target:
        if material_id:
            low = provider.query_materials_project(
                material_id=str(material_id).strip(),
                max_matches=page_limit,
                include_structure=False,
            )
        else:
            low = provider.query_materials_project(
                formula=str(formula).strip(),
                max_matches=page_limit,
                include_structure=False,
            )
        if low.get("status") == "error":
            return low

        raw = dict(low.get("result") or {})
        matches = list(raw.get("matches") or [])
        profile = matches[0] if matches else None
        total_doc = int(raw.get("total_doc") or len(matches))
        selection_rule = (
            "按 material_id 精确匹配。"
            if material_id
            else "精确化学式匹配后按 energy_above_hull 升序；profile 使用第一条记录。"
        )
        target = str(material_id or formula or "").strip()
        key_points: list[str] = []
        if formula and len(matches) > 1:
            key_points.append(
                f"该化学式返回 {len(matches)} 个条目；profile 按 e_hull 最低规则选择。"
            )
        result = {
            "mode": "lookup",
            "criteria": {
                "target_type": "material_id" if material_id else "formula",
                "target": target,
            },
            "selection_rule": selection_rule,
            "profile": profile,
            "polymorphs": matches if formula else [],
            "candidates": [],
            "returned": len(matches),
            "total_doc": total_doc,
            "truncated": len(matches) < total_doc,
            "decision_summary": _decision_summary(
                _lookup_headline(profile, target),
                selection_rule=selection_rule,
                key_points=key_points,
            ),
            "units": raw.get("units") or {},
            "provenance": _provenance(raw, low),
            "source": raw.get("source") or low.get("source"),
            "api_version": raw.get("api_version"),
            "retrieved_at": raw.get("retrieved_at"),
            "cache_hit": bool(raw.get("cache_hit")),
        }
        return {
            "status": low.get("status") or "ok",
            "result": result,
            "source": low.get("source"),
            "caveat": low.get("caveat"),
        }

    low = provider.screen_materials_project(
        elements=elements,
        exclude_elements=exclude_elements,
        chemsys=chemsys,
        band_gap_min=band_gap_min,
        band_gap_max=band_gap_max,
        energy_above_hull_min=energy_above_hull_min,
        energy_above_hull_max=energy_above_hull_max,
        formation_energy_per_atom_min=formation_energy_per_atom_min,
        formation_energy_per_atom_max=formation_energy_per_atom_max,
        is_stable=is_stable,
        is_metal=is_metal,
        crystal_system=crystal_system,
        nelements_min=nelements_min,
        nelements_max=nelements_max,
        sort_by=sort_by,
        descending=descending,
        limit=page_limit,
        offset=0,
    )
    if low.get("status") == "error":
        return low

    raw = dict(low.get("result") or {})
    query = raw.get("query") if isinstance(raw.get("query"), dict) else {}
    criteria = _compact_criteria(query.get("criteria") or {})
    candidates = list(raw.get("matches") or [])
    total_doc = int(raw.get("total_doc") or len(candidates))
    order_text = str(raw.get("sort_by") or sort_by) + (
        " 降序" if raw.get("descending") else " 升序"
    )
    selection_rule = f"按 {order_text}排序；空值置后，同值按 material_id 升序。"
    if candidates:
        top = candidates[0]
        headline = (
            f"命中 {total_doc} 条，返回 {len(candidates)} 条；"
            f"首条为 {top.get('material_id') or '未知 ID'} {top.get('formula') or '未知化学式'}。"
        )
    else:
        headline = "未筛到满足条件的 Materials Project 条目。"
    result = {
        "mode": "screen",
        "criteria": criteria,
        "selection_rule": selection_rule,
        "profile": None,
        "polymorphs": [],
        "candidates": candidates,
        "returned": len(candidates),
        "total_doc": total_doc,
        "truncated": bool(raw.get("truncated")),
        "sort_by": raw.get("sort_by") or sort_by,
        "descending": bool(raw.get("descending")),
        "decision_summary": _decision_summary(
            headline,
            selection_rule=selection_rule,
        ),
        "units": raw.get("units") or {},
        "provenance": _provenance(raw, low),
        "source": raw.get("source") or low.get("source"),
        "api_version": raw.get("api_version"),
        "retrieved_at": raw.get("retrieved_at"),
        "cache_hit": bool(raw.get("cache_hit")),
    }
    return {
        "status": low.get("status") or "ok",
        "result": result,
        "source": low.get("source"),
        "caveat": low.get("caveat"),
    }


def _property_tradeoff(
    prop: str,
    matrix: list[dict[str, Any]],
    units: dict[str, Any],
) -> dict[str, Any]:
    identified: list[tuple[str, Any]] = []
    missing_ids: list[str] = []
    for row in matrix:
        identity = str(row.get("material_id") or row.get("identifier") or "unknown")
        value = row.get(prop)
        if row.get("found") and value is not None:
            identified.append((identity, value))
        else:
            missing_ids.append(identity)
    entry: dict[str, Any] = {
        "property": prop,
        "label": _PROPERTY_LABELS.get(prop, prop),
        "unit": units.get(prop),
        "present_count": len(identified),
        "missing_material_ids": missing_ids,
    }
    if not identified:
        entry["kind"] = "unavailable"
        return entry
    if all(isinstance(value, bool) for _, value in identified):
        entry.update({
            "kind": "boolean",
            "true_material_ids": [ident for ident, value in identified if value],
            "false_material_ids": [ident for ident, value in identified if not value],
        })
        return entry
    if all(
        isinstance(value, (int, float)) and not isinstance(value, bool)
        for _, value in identified
    ):
        numeric = [(ident, float(value)) for ident, value in identified]
        low = min(value for _, value in numeric)
        high = max(value for _, value in numeric)
        entry.update({
            "kind": "numeric",
            "min": round(low, 8),
            "min_material_ids": [ident for ident, value in numeric if value == low],
            "max": round(high, 8),
            "max_material_ids": [ident for ident, value in numeric if value == high],
            "spread": round(high - low, 8),
        })
        return entry
    entry.update({
        "kind": "categorical",
        "values": {ident: value for ident, value in identified},
    })
    return entry


def compare_materials(
    identifiers: list[str] | None = None,
    properties: list[str] | None = None,
) -> dict[str, Any]:
    """Compare 2-10 materials as a deterministic property matrix with tradeoffs."""
    low = provider.compare_materials_project(
        identifiers=identifiers,
        properties=properties,
    )
    if low.get("status") == "error":
        return low

    raw = dict(low.get("result") or {})
    selected_properties = list(raw.get("properties") or [])
    units = dict(raw.get("units") or {})
    matrix: list[dict[str, Any]] = []
    for row in raw.get("rows") or []:
        if not isinstance(row, dict):
            continue
        values = row.get("values") if isinstance(row.get("values"), dict) else {}
        matrix_row: dict[str, Any] = {
            "identifier": row.get("identifier"),
            "found": bool(row.get("found")),
            "material_id": row.get("material_id"),
            "formula": row.get("formula") or values.get("formula"),
            "candidate_count": row.get("candidate_count", 0),
            "resolution_rule": row.get("selection_rule"),
        }
        for prop in selected_properties:
            matrix_row[prop] = values.get(prop)
        matrix.append(matrix_row)

    tradeoffs = [
        _property_tradeoff(prop, matrix, units)
        for prop in selected_properties
    ]
    selection_rule = (
        "mp-id 按 ID 精确匹配；化学式按精确式匹配并选择 energy_above_hull 最低条目；"
        "不计算主观总分。"
    )
    found_count = int(raw.get("found_count") or 0)
    requested_count = int(raw.get("requested_count") or len(matrix))
    missing_identifiers = [
        str(row.get("identifier"))
        for row in matrix
        if not row.get("found")
    ]
    key_points = [
        f"共 {len(selected_properties)} 个对比字段；缺失值保持 null。",
    ]
    if missing_identifiers:
        key_points.append("未解析条目：" + "、".join(missing_identifiers) + "。")
    result = {
        "properties": selected_properties,
        "property_columns": [
            {
                "property": prop,
                "label": _PROPERTY_LABELS.get(prop, prop),
                "unit": units.get(prop),
            }
            for prop in selected_properties
        ],
        "matrix": matrix,
        "tradeoffs": tradeoffs,
        "found_count": found_count,
        "requested_count": requested_count,
        "selection_rule": selection_rule,
        "decision_summary": _decision_summary(
            f"共请求 {requested_count} 个材料，命中 {found_count} 个。",
            selection_rule=selection_rule,
            key_points=key_points,
        ),
        "units": units,
        "provenance": _provenance(raw, low),
        "source": raw.get("source") or low.get("source"),
        "api_version": raw.get("api_version"),
        "retrieved_at": raw.get("retrieved_at"),
        "cache_hit": bool(raw.get("cache_hit")),
    }
    caveat = str(low.get("caveat") or "").strip()
    tradeoff_note = "该工具只做确定性性质并排，不生成无明确偏好的主观排序。"
    return {
        "status": low.get("status") or "ok",
        "result": result,
        "source": low.get("source"),
        "caveat": f"{caveat} {tradeoff_note}".strip(),
    }



__all__ = [
    "compare_materials",
    "discover_materials",
]
