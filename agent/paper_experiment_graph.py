"""Deterministic, traceable paper-to-experiment data structures.

This module turns existing paper, recipe and curve artifacts into one
source-grounded graph:

    Paper -> Figure -> Panel -> Axis / Curve
      |         |
      |         +-> Caption
      +-> Material -> Sample -> Experimental condition

The graph never fills a missing field by guessing.  Confidence values are
routing/extraction heuristics, not calibrated scientific probabilities.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


SCHEMA_VERSION = "mat-ai/paper-experimental-data/v1"
GENERATOR = "deterministic_paper_experiment_graph_v1"
CONFIDENCE_KIND = "rule_and_geometry_heuristic"

_MISSING = object()

_CATEGORY_FIELDS = {
    "heating_rate": "heating_rate",
    "temperature": "temperature",
    "time": "time",
    "pressure": "pressure",
    "concentration": "concentration",
    "voltage": "voltage",
    "voltage_window": "voltage_window",
    "current_density": "current_density",
    "c_rate": "c_rate",
    "rotation_speed": "rotation_speed",
    "cycles": "cycle_count",
    "cycle_count": "cycle_count",
    "atmosphere": "atmosphere",
    "electrolyte": "electrolyte",
    "pH": "pH",
    "measurement_method": "measurement_method",
    "performance": "reported_performance_metric",
}

_CATEGORY_LABELS = {
    "heating_rate": "升温速率",
    "temperature": "温度",
    "time": "时间",
    "pressure": "压力",
    "concentration": "浓度",
    "voltage": "电压",
    "voltage_window": "电压窗口",
    "current_density": "电流密度",
    "c_rate": "倍率",
    "rotation_speed": "转速",
    "cycle_count": "循环次数",
    "atmosphere": "气氛",
    "electrolyte": "电解液",
    "pH": "pH",
    "measurement_method": "测量/表征方法",
    "reported_performance_metric": "报告的性能指标",
    "precursor_amount": "前驱体用量",
}

_SAMPLE_REQUIRED_FIELDS = (
    "material_formula",
    "sample_name",
    "preparation_method",
    "temperature",
    "time",
    "pressure",
    "electrolyte",
    "voltage_window",
    "current_density",
    "c_rate",
    "cycle_count",
    "measurement_method",
)

# In a paper with exactly one extracted recipe sample, electrochemical and
# measurement conditions can be linked to that sample without repeating the
# chemical formula in the same sentence.  Keep this heuristic deliberately
# narrow and label it as such; papers with multiple samples must use explicit
# evidence instead of context-based attribution.
_SINGLE_SAMPLE_CONTEXT_FIELDS = {
    "electrolyte",
    "voltage",
    "voltage_window",
    "current_density",
    "c_rate",
    "cycle_count",
    "measurement_method",
}

_ELECTROLYTE_SALT_RE = re.compile(
    r"(?P<value>"
    r"(?:\d+(?:\.\d+)?\s*(?:M|mol\s*L[-−]1|mol/L)\s+)?"
    r"(?:LiPF6|LiTFSI|LiFSI|LiBF4|NaPF6|NaClO4|NaTFSI|KOH|H2SO4|NaOH|H3PO4)"
    r"(?:\s+(?:in|dissolved in)\s+[A-Za-z0-9()/:\- ]{1,60})?"
    r")",
    re.IGNORECASE,
)
_VOLTAGE_WINDOW_RE = re.compile(
    r"(?P<low>\d+(?:\.\d+)?)\s*(?:-|–|~|to)\s*"
    r"(?P<high>\d+(?:\.\d+)?)\s*V\b",
    re.IGNORECASE,
)
_C_RATE_RE = re.compile(r"(?<![°\d.])(?P<value>\d+(?:\.\d+)?)\s*C\b")


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _collapse(value: Any) -> str:
    return " ".join(str(value or "").split()).strip()


def _excerpt(text: str, start: int, end: int, radius: int = 90) -> str:
    left = max(0, int(start) - radius)
    right = min(len(text), int(end) + radius)
    value = text[left:right].strip(" ,;:，；：")
    prefix = "…" if left > 0 else ""
    suffix = "…" if right < len(text) else ""
    return f"{prefix}{value}{suffix}"[:500]


def _as_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in {float("inf"), float("-inf")}:
        return None
    return number


def _clamp_confidence(value: Any) -> float | None:
    if isinstance(value, dict):
        value = (
            value.get("overall")
            or value.get("confidence")
            or value.get("score")
        )
    number = _as_float(value)
    if number is None:
        return None
    return round(max(0.0, min(1.0, number)), 4)


def _bbox_list(value: Any) -> list[float] | None:
    if not isinstance(value, (list, tuple)) or len(value) < 4:
        return None
    try:
        result = [float(item) for item in value[:4]]
    except (TypeError, ValueError):
        return None
    return result if all(item == item for item in result) else None


def _normalize_pages(page_text: Iterable[dict[str, Any]] | None) -> list[dict[str, Any]]:
    pages: list[dict[str, Any]] = []
    for index, item in enumerate(page_text or [], 1):
        if not isinstance(item, dict):
            continue
        pages.append({
            "page": int(item.get("page") or index),
            "text": str(item.get("text") or ""),
        })
    return pages


def _safe_relative(value: Any, root: Path | None) -> str | None:
    if not value:
        return None
    path = Path(str(value))
    if root is not None:
        try:
            return str(path.resolve().relative_to(root.resolve())).replace("\\", "/")
        except (OSError, ValueError):
            pass
    if not path.is_absolute():
        return str(path).replace("\\", "/")
    return path.name


def _resolve_artifact(value: Any, root: Path | None) -> tuple[Path | None, str | None]:
    if not value or root is None:
        return None, _safe_relative(value, root)
    candidate = Path(str(value))
    if not candidate.is_absolute():
        candidate = root / candidate
    try:
        resolved = candidate.resolve()
        resolved.relative_to(root.resolve())
    except (OSError, ValueError):
        return None, None
    if not resolved.is_file():
        return None, None
    return resolved, str(resolved.relative_to(root.resolve())).replace("\\", "/")


def _first_not_none(*values: Any) -> Any:
    for value in values:
        if value is not None and value != "":
            return value
    return None


def _condition_identity(field: str, value: Any, unit: Any) -> tuple[str, str]:
    """Normalize comparison keys without rewriting the reported value."""

    text_value = _collapse(value)
    text_unit = _collapse(unit)
    try:
        number = float(text_value)
        normalized_value = f"{number:g}"
    except (TypeError, ValueError):
        normalized_value = re.sub(r"\s+", "", text_value).lower()
    lowered_unit = text_unit.lower().replace("º", "°")
    if field == "temperature" and lowered_unit in {
        "°c", "℃", "c", "deg c", "degree c", "degrees c",
    }:
        normalized_unit = "c"
    elif field == "time":
        try:
            number = float(normalized_value)
        except ValueError:
            number = None
        if number is not None:
            if lowered_unit in {"h", "hr", "hrs", "hour", "hours"}:
                normalized_value = f"{number * 60:g}"
                normalized_unit = "min"
            elif lowered_unit in {"s", "sec", "secs", "second", "seconds"}:
                normalized_value = f"{number / 60:g}"
                normalized_unit = "min"
            elif lowered_unit in {"d", "day", "days"}:
                normalized_value = f"{number * 1440:g}"
                normalized_unit = "min"
            else:
                normalized_unit = lowered_unit
        else:
            normalized_unit = lowered_unit
    elif field == "cycle_count" and lowered_unit in {
        "cycle", "cycles", "iteration", "iterations",
    }:
        normalized_unit = "cycles"
    elif field == "c_rate":
        normalized_unit = "c"
    else:
        normalized_unit = lowered_unit
    return normalized_value, normalized_unit


class _EvidenceStore:
    def __init__(self) -> None:
        self.items: list[dict[str, Any]] = []
        self._by_key: dict[tuple[Any, ...], str] = {}
        self._by_id: dict[str, dict[str, Any]] = {}

    def add(
        self,
        *,
        kind: str,
        text: str | None = None,
        page: int | None = None,
        section: str | None = None,
        char_start: int | None = None,
        char_end: int | None = None,
        bbox: list[float] | None = None,
        source_path: str | None = None,
        source_sha256: str | None = None,
        figure_id: str | None = None,
        panel_id: str | None = None,
        curve_id: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> str:
        normalized_text = _collapse(text)
        bbox_tuple = tuple(bbox) if bbox else None
        key = (
            kind,
            page,
            char_start,
            char_end,
            bbox_tuple,
            source_path,
            figure_id,
            panel_id,
            curve_id,
            normalized_text[:240],
        )
        existing = self._by_key.get(key)
        if existing:
            return existing
        evidence_id = f"ev_{len(self.items) + 1:04d}"
        record: dict[str, Any] = {
            "evidence_id": evidence_id,
            "kind": kind,
            "source_type": "document_text" if page is not None else "artifact",
            "source_path": source_path,
            "source_sha256": source_sha256,
            "page": page,
            "section": section,
            "text": normalized_text[:500] if normalized_text else None,
            "char_start": char_start,
            "char_end": char_end,
            "bbox": bbox,
            "figure_id": figure_id,
            "panel_id": panel_id,
            "curve_id": curve_id,
        }
        if extra:
            record.update(extra)
        self.items.append(record)
        self._by_key[key] = evidence_id
        self._by_id[evidence_id] = record
        return evidence_id

    def get(self, evidence_id: str | None) -> dict[str, Any] | None:
        return self._by_id.get(str(evidence_id)) if evidence_id else None


def _text_occurrences(
    pages: list[dict[str, Any]],
    phrase: str,
    *,
    limit: int = 3,
    case_sensitive: bool = True,
) -> list[tuple[dict[str, Any], int, int, str]]:
    needle = str(phrase or "")
    if not needle:
        return []
    matches: list[tuple[dict[str, Any], int, int, str]] = []
    for page in pages:
        text = str(page.get("text") or "")
        haystack = text if case_sensitive else text.lower()
        target = needle if case_sensitive else needle.lower()
        start = 0
        while len(matches) < limit:
            position = haystack.find(target, start)
            if position < 0:
                break
            left = text[max(0, position - 24):position]
            right = text[position + len(needle):position + len(needle) + 24]
            bounded = (
                (not left or not re.match(r"[A-Za-z0-9]", left[-1:]))
                and (not right or not re.match(r"[A-Za-z0-9]", right[:1]))
            )
            if bounded:
                matches.append((
                    page,
                    position,
                    position + len(needle),
                    _excerpt(text, position, position + len(needle)),
                ))
                break
            start = position + max(1, len(needle))
    return matches


def _add_phrase_evidence(
    store: _EvidenceStore,
    pages: list[dict[str, Any]],
    phrase: str,
    *,
    kind: str,
    source_path: str | None,
    source_sha256: str | None,
    section: str | None = None,
    limit: int = 3,
    case_sensitive: bool = False,
) -> tuple[list[str], list[dict[str, Any]]]:
    refs: list[str] = []
    locations: list[dict[str, Any]] = []
    for page, start, end, snippet in _text_occurrences(
        pages,
        phrase,
        limit=limit,
        case_sensitive=case_sensitive,
    ):
        ref = store.add(
            kind=kind,
            text=snippet,
            page=int(page["page"]),
            section=section,
            char_start=start,
            char_end=end,
            source_path=source_path,
            source_sha256=source_sha256,
        )
        refs.append(ref)
        locations.append({
            "page": int(page["page"]),
            "char_start": start,
            "char_end": end,
            "evidence_ref": ref,
        })
    return list(dict.fromkeys(refs)), locations


def _metadata_evidence(
    store: _EvidenceStore,
    pages: list[dict[str, Any]],
    metadata_values: dict[str, Any],
    *,
    source_path: str | None,
    source_sha256: str | None,
) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    for field, raw_value in metadata_values.items():
        value = raw_value
        if isinstance(value, list):
            value = value[0] if value else None
        value_text = _collapse(value)
        if not value_text:
            output[field] = {
                "present": False,
                "evidence_refs": [],
                "source_locations": [],
            }
            continue
        phrase = value_text[:120]
        if field == "abstract" and len(phrase) > 80:
            phrase = phrase[:80]
        refs, locations = _add_phrase_evidence(
            store,
            pages,
            phrase,
            kind="paper_metadata",
            source_path=source_path,
            source_sha256=source_sha256,
            section="metadata",
            limit=1,
            case_sensitive=False,
        )
        if not refs:
            refs = [store.add(
                kind="paper_metadata",
                text=value_text[:500],
                source_path=source_path,
                source_sha256=source_sha256,
                section="metadata",
                extra={"metadata_field": field, "match_status": "metadata_only"},
            )]
            locations = [{
                "page": None,
                "char_start": None,
                "char_end": None,
                "evidence_ref": refs[0],
            }]
        output[field] = {
            "present": True,
            "evidence_refs": refs,
            "source_locations": locations,
        }
    return output


def _formula_key(value: str) -> str:
    return re.sub(r"\s+", "", str(value or "")).lower()


def _build_materials(
    store: _EvidenceStore,
    pages: list[dict[str, Any]],
    *,
    paper_brief: dict[str, Any] | None,
    recipe: dict[str, Any] | None,
    source_path: str | None,
    source_sha256: str | None,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    formulas: dict[str, dict[str, Any]] = {}
    material_types: dict[str, dict[str, Any]] = {}

    def add_formula(value: Any, role: str, mentions: int | None = None) -> None:
        formula = _collapse(value)
        if not formula:
            return
        key = _formula_key(formula)
        current = formulas.setdefault(key, {
            "formula": formula,
            "roles": set(),
            "mentions": 0,
        })
        current["roles"].add(role)
        if mentions is not None:
            current["mentions"] = max(int(current["mentions"] or 0), int(mentions))

    brief_materials = (
        (paper_brief or {}).get("materials")
        if isinstance((paper_brief or {}).get("materials"), dict)
        else {}
    )
    for formula in brief_materials.get("formulas") or []:
        add_formula(formula, "paper_mention")
    for item in brief_materials.get("types") or []:
        if not isinstance(item, dict):
            continue
        name = _collapse(item.get("name_en") or item.get("name_zh"))
        if not name:
            continue
        key = name.lower()
        current = material_types.setdefault(key, {
            "name": name,
            "name_en": item.get("name_en"),
            "name_zh": item.get("name_zh"),
            "mentions": int(item.get("mentions") or 0),
        })
        current["mentions"] = max(
            int(current.get("mentions") or 0),
            int(item.get("mentions") or 0),
        )

    recipe_sample = (recipe or {}).get("sample") if isinstance((recipe or {}).get("sample"), dict) else {}
    recipe_recipe = (recipe or {}).get("recipe") if isinstance((recipe or {}).get("recipe"), dict) else {}
    for value in recipe_sample.get("formula_candidates") or []:
        add_formula(value, "recipe_candidate")
    if recipe_sample.get("formula"):
        add_formula(recipe_sample.get("formula"), "recipe_target")
    for item in recipe_recipe.get("precursors") or []:
        if not isinstance(item, dict):
            continue
        value = item.get("formula") or item.get("name")
        if value:
            add_formula(value, "recipe_precursor")

    records: list[dict[str, Any]] = []
    formula_to_id: dict[str, str] = {}
    ordered_formulas = sorted(
        formulas.values(),
        key=lambda item: (
            "recipe_target" not in item["roles"],
            "paper_mention" not in item["roles"],
            -int(item.get("mentions") or 0),
            str(item["formula"]).lower(),
        ),
    )
    for item in ordered_formulas:
        material_id = f"mat_{len(records) + 1:03d}"
        refs, locations = _add_phrase_evidence(
            store,
            pages,
            str(item["formula"]),
            kind="material_mention",
            source_path=source_path,
            source_sha256=source_sha256,
            limit=3,
            case_sensitive=True,
        )
        if not refs or any(
            str(role).startswith("recipe_")
            for role in item.get("roles") or []
        ):
            for evidence in (recipe or {}).get("evidence") or []:
                if not isinstance(evidence, dict):
                    continue
                evidence_text = _collapse(evidence.get("text"))
                if str(item["formula"]).lower() not in evidence_text.lower():
                    continue
                ref = store.add(
                    kind="material_recipe_mention",
                    text=evidence_text,
                    page=(
                        int(evidence["page"])
                        if evidence.get("page") is not None else None
                    ),
                    section=evidence.get("section"),
                    source_path="recipe_draft.json",
                    source_sha256=evidence.get("source_sha256"),
                )
                if ref not in refs:
                    refs.append(ref)
                    locations.append({
                        "page": (
                            int(evidence["page"])
                            if evidence.get("page") is not None else None
                        ),
                        "char_start": None,
                        "char_end": None,
                        "evidence_ref": ref,
                    })
        record = {
            "material_id": material_id,
            "kind": "chemical_formula",
            "formula": item["formula"],
            "name": item["formula"],
            "roles": sorted(item["roles"]),
            "mentions": int(item.get("mentions") or len(refs) or 0),
            "evidence_refs": refs,
            "source_locations": locations,
            "confidence": 0.88 if refs else 0.45,
            "confidence_kind": CONFIDENCE_KIND,
            "review_required": not bool(refs),
        }
        records.append(record)
        formula_to_id[_formula_key(str(item["formula"]))] = material_id

    for item in sorted(material_types.values(), key=lambda value: str(value["name"]).lower()):
        material_id = f"mat_{len(records) + 1:03d}"
        phrase = str(item.get("name_en") or item.get("name_zh") or item["name"])
        refs, locations = _add_phrase_evidence(
            store,
            pages,
            phrase,
            kind="material_type_mention",
            source_path=source_path,
            source_sha256=source_sha256,
            limit=2,
            case_sensitive=False,
        )
        records.append({
            "material_id": material_id,
            "kind": "material_type",
            "formula": None,
            "name": item["name"],
            "name_en": item.get("name_en"),
            "name_zh": item.get("name_zh"),
            "roles": ["material_type"],
            "mentions": int(item.get("mentions") or len(refs) or 0),
            "evidence_refs": refs,
            "source_locations": locations,
            "confidence": 0.78 if refs else 0.40,
            "confidence_kind": CONFIDENCE_KIND,
            "review_required": not bool(refs),
        })
    return records, formula_to_id


def _recipe_value(recipe: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(recipe, dict):
        return {}
    if isinstance(recipe.get("result"), dict) and "sample" not in recipe:
        return recipe["result"]
    return recipe


def _recipe_evidence_map(
    store: _EvidenceStore,
    recipe: dict[str, Any],
) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for item in recipe.get("evidence") or []:
        if not isinstance(item, dict):
            continue
        evidence_ref = store.add(
            kind=str(item.get("kind") or "recipe_evidence"),
            text=str(item.get("text") or ""),
            page=int(item["page"]) if item.get("page") is not None else None,
            section=item.get("section"),
            source_path=_safe_relative(
                item.get("source_file") or "recipe_draft.json",
                None,
            ),
            source_sha256=item.get("source_sha256"),
            extra={"recipe_evidence_id": item.get("evidence_id")},
        )
        if item.get("evidence_id"):
            mapping[str(item["evidence_id"])] = evidence_ref
    return mapping


def _build_recipe_sample(
    store: _EvidenceStore,
    recipe: dict[str, Any],
    *,
    material_by_formula: dict[str, str],
    page_count: int | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str | None, dict[str, str]]:
    if not recipe:
        return [], [], None, {}
    evidence_map = _recipe_evidence_map(store, recipe)
    sample_raw = recipe.get("sample") if isinstance(recipe.get("sample"), dict) else {}
    formula = _collapse(sample_raw.get("formula")) or None
    if not formula:
        return [], [], None, evidence_map

    material_id = material_by_formula.get(_formula_key(formula))
    sample_id = "sample_001"
    recipe_confidence = _clamp_confidence(sample_raw.get("confidence"))
    if recipe_confidence is None:
        recipe_confidence = _clamp_confidence(
            (recipe.get("confidence") or {}).get("overall")
            if isinstance(recipe.get("confidence"), dict) else None
        )
    sample_refs: list[str] = []
    page_values = [
        int(store.get(ref)["page"])
        for ref in evidence_map.values()
        if store.get(ref) and store.get(ref).get("page") is not None
    ]
    sample_page = min(page_values) if page_values else None

    recipe_recipe = recipe.get("recipe") if isinstance(recipe.get("recipe"), dict) else {}
    recipe_process = recipe.get("process") if isinstance(recipe.get("process"), dict) else {}
    precursors: list[dict[str, Any]] = []
    for index, item in enumerate(recipe_recipe.get("precursors") or [], 1):
        if not isinstance(item, dict):
            continue
        original_ref = str(item.get("evidence_ref") or "")
        ref = evidence_map.get(original_ref)
        refs = [ref] if ref else []
        sample_refs.extend(refs)
        precursors.append({
            "precursor_id": f"precursor_{index:02d}",
            "name": item.get("name") or item.get("formula"),
            "formula": item.get("formula"),
            "amount": item.get("amount"),
            "unit": item.get("unit"),
            "evidence_refs": refs,
            "review_required": not bool(refs),
        })

    steps: list[dict[str, Any]] = []
    conditions: list[dict[str, Any]] = []
    for index, item in enumerate(recipe_process.get("steps") or [], 1):
        if not isinstance(item, dict):
            continue
        ref = evidence_map.get(str(item.get("evidence_ref") or ""))
        refs = [ref] if ref else []
        sample_refs.extend(refs)
        source_item = store.get(ref) or {}
        duration_min = _as_float(item.get("duration_min"))
        time_hours = (
            round(duration_min / 60.0, 6)
            if duration_min is not None else None
        )
        step_record = {
            "step_id": f"sample_step_{index:02d}",
            "step_index": int(item.get("step") or index),
            "operation": item.get("operation"),
            "temperature_c": item.get("temperature_c"),
            "temperature_range_c": item.get("temperature_range_c"),
            "duration_min": duration_min,
            "time_h": time_hours,
            "atmosphere": item.get("atmosphere"),
            "raw_clause": _collapse(item.get("raw_clause"))[:600] or None,
            "evidence_refs": refs,
            "confidence": 0.82 if refs else 0.40,
            "confidence_kind": CONFIDENCE_KIND,
            "review_required": not bool(refs),
        }
        steps.append(step_record)
        step_conditions: list[tuple[str, Any, str]] = []
        if item.get("temperature_c") is not None:
            step_conditions.append(("temperature", item.get("temperature_c"), "C"))
        elif item.get("temperature_range_c"):
            values = item.get("temperature_range_c") or []
            if len(values) >= 2:
                step_conditions.append((
                    "temperature",
                    f"{values[0]}-{values[1]}",
                    "C",
                ))
        if duration_min is not None:
            step_conditions.append(("time", duration_min, "min"))
        if item.get("atmosphere"):
            step_conditions.append(("atmosphere", item.get("atmosphere"), ""))
        for field, value, unit in step_conditions:
            conditions.append({
                "field": field,
                "category": field,
                "label_zh": _CATEGORY_LABELS.get(field, field),
                "value": value,
                "unit": unit,
                "page": source_item.get("page"),
                "scope": "preparation",
                "linked_sample_id": sample_id,
                "linkage_status": "recipe_step",
                "evidence_refs": refs,
                "source_locations": [{
                    "page": source_item.get("page"),
                    "char_start": None,
                    "char_end": None,
                    "evidence_ref": ref,
                }] if ref else [],
                "confidence": 0.86 if refs else 0.45,
                "confidence_kind": CONFIDENCE_KIND,
                "review_required": not bool(refs),
            })

    operations = [
        str(step.get("operation"))
        for step in steps
        if step.get("operation")
    ]
    sample = {
        "sample_id": sample_id,
        "label": formula,
        "sample_name": None,
        "formula": formula,
        "material_id": material_id,
        "role": "recipe_target",
        "page": sample_page,
        "preparation": {
            "methods": list(dict.fromkeys(operations)),
            "precursors": precursors,
            "solvents": list(recipe_recipe.get("solvents") or []),
            "steps": steps,
        },
        "missing_fields": [],
        "evidence_refs": list(dict.fromkeys(sample_refs)),
        "source_locations": [{
            "page": sample_page,
            "char_start": None,
            "char_end": None,
            "evidence_ref": ref,
        } for ref in list(dict.fromkeys(sample_refs))],
        "confidence": recipe_confidence if recipe_confidence is not None else 0.60,
        "confidence_kind": CONFIDENCE_KIND,
        "review_required": bool(
            recipe.get("review_required")
            or not sample_refs
            or not operations
        ),
    }
    return [sample], conditions, sample_id, evidence_map


def _find_condition_evidence(
    store: _EvidenceStore,
    pages: list[dict[str, Any]],
    *,
    page_number: int | None,
    value: Any,
    unit: Any,
    evidence_text: str | None,
    source_path: str | None,
    source_sha256: str | None,
) -> tuple[list[str], list[dict[str, Any]], float]:
    candidates = [
        page for page in pages
        if page_number is None or int(page["page"]) == int(page_number)
    ] or pages
    inner = _collapse(evidence_text).strip("…")
    for page in candidates:
        text = str(page.get("text") or "")
        positions: list[tuple[int, int]] = []
        if inner and len(inner) >= 6:
            index = text.find(inner)
            if index >= 0:
                positions.append((index, index + len(inner)))
        if not positions:
            value_text = _collapse(value)
            unit_text = _collapse(unit)
            pattern = re.compile(
                rf"(?<![A-Za-z0-9]){re.escape(value_text)}"
                rf"(?:\s*{re.escape(unit_text)})?"
                if unit_text else
                rf"(?<![A-Za-z0-9]){re.escape(value_text)}(?![A-Za-z0-9])",
                re.IGNORECASE,
            )
            match = pattern.search(text)
            if match:
                positions.append((match.start(), match.end()))
        if positions:
            start, end = positions[0]
            ref = store.add(
                kind="experimental_condition",
                text=_excerpt(text, start, end),
                page=int(page["page"]),
                char_start=start,
                char_end=end,
                source_path=source_path,
                source_sha256=source_sha256,
            )
            location = {
                "page": int(page["page"]),
                "char_start": start,
                "char_end": end,
                "evidence_ref": ref,
            }
            return [ref], [location], 0.90 if inner and positions else 0.72
    if evidence_text:
        ref = store.add(
            kind="experimental_condition",
            text=evidence_text,
            page=page_number,
            source_path=source_path,
            source_sha256=source_sha256,
        )
        return [ref], [{
            "page": page_number,
            "char_start": None,
            "char_end": None,
            "evidence_ref": ref,
        }], 0.55
    return [], [], 0.0


def _link_sample_by_text(
    samples: list[dict[str, Any]],
    text: str,
) -> tuple[str | None, str, float]:
    lowered = str(text or "").lower()
    matches: list[str] = []
    for sample in samples:
        formula = str(sample.get("formula") or "")
        if formula and formula.lower() in lowered:
            matches.append(str(sample["sample_id"]))
    unique = list(dict.fromkeys(matches))
    if len(unique) == 1:
        return unique[0], "explicit_formula_in_evidence", 0.96
    if len(unique) > 1:
        return None, "multiple_sample_formulas_in_evidence", 0.0
    return None, "not_explicitly_linked", 0.0


def _link_condition_to_sample(
    samples: list[dict[str, Any]],
    text: str,
    *,
    field: str,
    scope: str,
) -> tuple[str | None, str, float]:
    linked_sample, linkage, link_confidence = _link_sample_by_text(samples, text)
    if linked_sample:
        return linked_sample, linkage, link_confidence
    if (
        len(samples) == 1
        and field in _SINGLE_SAMPLE_CONTEXT_FIELDS
        and scope in {"measurement", "reported_condition"}
    ):
        return (
            str(samples[0].get("sample_id")),
            "single_sample_context",
            0.65,
        )
    return None, linkage, 0.0


def _extract_supplemental_conditions(
    pages: list[dict[str, Any]],
    paper_brief: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    conditions: list[dict[str, Any]] = []
    for page in pages:
        text = str(page.get("text") or "")
        for match in _ELECTROLYTE_SALT_RE.finditer(text):
            context = text[max(0, match.start() - 120):match.end() + 80]
            if not re.search(
                r"\b(?:electrolyte|solution|cells?|cycling|electrochemical|using|filled with)\b",
                context,
                re.IGNORECASE,
            ):
                continue
            conditions.append({
                "field": "electrolyte",
                "category": "electrolyte",
                "value": _collapse(match.group("value"))[:180],
                "unit": "",
                "page": int(page["page"]),
                "char_start": match.start("value"),
                "char_end": match.end("value"),
                "evidence": _excerpt(text, match.start(), match.end()),
                "match_quality": 0.82,
            })
        for match in _VOLTAGE_WINDOW_RE.finditer(text):
            context = text[max(0, match.start() - 120):match.end() + 90]
            if not re.search(
                r"voltage\s+(?:window|range)|cycl|charge|discharge|cut-?off|scan|between",
                context,
                re.IGNORECASE,
            ):
                continue
            conditions.append({
                "field": "voltage_window",
                "category": "voltage_window",
                "value": f"{match.group('low')}-{match.group('high')}",
                "unit": "V",
                "page": int(page["page"]),
                "char_start": match.start(),
                "char_end": match.end(),
                "evidence": _excerpt(text, match.start(), match.end()),
                "match_quality": 0.86,
            })
        for match in _C_RATE_RE.finditer(text):
            context = text[max(0, match.start() - 100):match.end() + 80]
            if not re.search(
                r"\b(?:C[- ]?rate|rate|charge|discharge|cycling)\b",
                context,
                re.IGNORECASE,
            ):
                continue
            conditions.append({
                "field": "c_rate",
                "category": "c_rate",
                "value": match.group("value"),
                "unit": "C",
                "page": int(page["page"]),
                "char_start": match.start(),
                "char_end": match.end(),
                "evidence": _excerpt(text, match.start(), match.end()),
                "match_quality": 0.80,
            })

    techniques = (
        (paper_brief or {}).get("techniques")
        if isinstance((paper_brief or {}).get("techniques"), list)
        else []
    )
    for item in techniques:
        if not isinstance(item, dict):
            continue
        name = _collapse(item.get("name"))
        if not name:
            continue
        pattern = re.compile(rf"(?<![A-Za-z0-9]){re.escape(name)}(?![A-Za-z0-9])")
        for page in pages:
            text = str(page.get("text") or "")
            match = pattern.search(text)
            if not match:
                continue
            conditions.append({
                "field": "measurement_method",
                "category": "measurement_method",
                "value": name,
                "unit": "",
                "page": int(page["page"]),
                "char_start": match.start(),
                "char_end": match.end(),
                "evidence": _excerpt(text, match.start(), match.end()),
                "match_quality": 0.82,
            })
            break
    return conditions


def _build_conditions(
    store: _EvidenceStore,
    pages: list[dict[str, Any]],
    *,
    paper_brief: dict[str, Any] | None,
    samples: list[dict[str, Any]],
    recipe_conditions: list[dict[str, Any]],
    source_path: str | None,
    source_sha256: str | None,
) -> list[dict[str, Any]]:
    conditions: list[dict[str, Any]] = []
    by_key: dict[tuple[Any, ...], dict[str, Any]] = {}

    def add_condition(item: dict[str, Any]) -> None:
        field = str(item.get("field") or "unknown")
        value = item.get("value")
        unit = item.get("unit") or ""
        normalized_value, normalized_unit = _condition_identity(
            field,
            value,
            unit,
        )
        sample_key = (
            item.get("linked_sample_id")
            if len(samples) > 1 else None
        )
        key = (
            field,
            normalized_value,
            normalized_unit,
            item.get("page"),
            sample_key,
        )
        existing = by_key.get(key)
        if existing:
            existing["evidence_refs"] = list(dict.fromkeys([
                *(existing.get("evidence_refs") or []),
                *(item.get("evidence_refs") or []),
            ]))
            existing["source_locations"] = [
                *(existing.get("source_locations") or []),
                *(item.get("source_locations") or []),
            ]
            existing["confidence"] = max(
                float(existing.get("confidence") or 0.0),
                float(item.get("confidence") or 0.0),
            )
            if not existing.get("linked_sample_id") and item.get("linked_sample_id"):
                existing["linked_sample_id"] = item.get("linked_sample_id")
                existing["linkage_status"] = item.get("linkage_status")
                existing["linkage_confidence"] = item.get("linkage_confidence")
            if item.get("scope") == "preparation":
                existing["scope"] = "preparation"
            existing["review_required"] = not bool(existing.get("evidence_refs"))
            return
        by_key[key] = item
        conditions.append(item)

    for item in recipe_conditions:
        add_condition(dict(item))

    brief_conditions = (
        (paper_brief or {}).get("experimental_conditions")
        if isinstance((paper_brief or {}).get("experimental_conditions"), list)
        else []
    )
    for item in brief_conditions:
        if not isinstance(item, dict):
            continue
        category = str(item.get("category") or "unknown")
        field = _CATEGORY_FIELDS.get(category, category)
        page_number = int(item["page"]) if item.get("page") is not None else None
        refs, locations, match_quality = _find_condition_evidence(
            store,
            pages,
            page_number=page_number,
            value=item.get("value"),
            unit=item.get("unit"),
            evidence_text=item.get("evidence"),
            source_path=source_path,
            source_sha256=source_sha256,
        )
        evidence_text = str(item.get("evidence") or "")
        linked_sample, linkage, link_confidence = _link_condition_to_sample(
            samples,
            evidence_text,
            field=field,
            scope="reported_condition",
        )
        confidence = min(match_quality, 0.90) if linked_sample else match_quality
        if linkage == "explicit_formula_in_evidence":
            confidence = min(0.95, confidence + 0.05)
        add_condition({
            "field": field,
            "category": category,
            "label_zh": item.get("label_zh") or _CATEGORY_LABELS.get(field, field),
            "value": item.get("value"),
            "unit": item.get("unit") or "",
            "page": page_number,
            "scope": "reported_condition",
            "linked_sample_id": linked_sample,
            "linkage_status": linkage,
            "linkage_confidence": link_confidence if linked_sample else None,
            "evidence_refs": refs,
            "source_locations": locations,
            "confidence": round(confidence, 4),
            "confidence_kind": CONFIDENCE_KIND,
            "review_required": not bool(refs),
        })

    for item in _extract_supplemental_conditions(pages, paper_brief):
        page_number = int(item.get("page") or 0) or None
        ref = store.add(
            kind="experimental_condition",
            text=item.get("evidence"),
            page=page_number,
            char_start=item.get("char_start"),
            char_end=item.get("char_end"),
            source_path=source_path,
            source_sha256=source_sha256,
        )
        scope = (
            "measurement"
            if item["field"] in {
                "measurement_method", "voltage_window", "c_rate",
                "cycle_count", "current_density", "electrolyte",
            } else "reported_condition"
        )
        linked_sample, linkage, link_confidence = _link_condition_to_sample(
            samples,
            str(item.get("evidence") or ""),
            field=item["field"],
            scope=scope,
        )
        add_condition({
            "field": item["field"],
            "category": item["category"],
            "label_zh": _CATEGORY_LABELS.get(item["field"], item["field"]),
            "value": item.get("value"),
            "unit": item.get("unit") or "",
            "page": page_number,
            "scope": scope,
            "linked_sample_id": linked_sample,
            "linkage_status": linkage,
            "linkage_confidence": link_confidence if linked_sample else None,
            "evidence_refs": [ref],
            "source_locations": [{
                "page": page_number,
                "char_start": item.get("char_start"),
                "char_end": item.get("char_end"),
                "evidence_ref": ref,
            }],
            "confidence": min(
                0.95,
                float(item.get("match_quality") or 0.6)
                + (0.05 if linkage == "explicit_formula_in_evidence" else 0.0),
            ),
            "confidence_kind": CONFIDENCE_KIND,
            "review_required": False,
        })

    conditions.sort(key=lambda item: (
        int(item.get("page") or 10**9),
        str(item.get("field") or ""),
        str(item.get("value") or ""),
    ))
    for index, item in enumerate(conditions, 1):
        item["condition_id"] = f"cond_{index:03d}"
    return conditions


def _compute_sample_missing_fields(
    samples: list[dict[str, Any]],
    conditions: list[dict[str, Any]],
) -> None:
    by_sample: dict[str, list[dict[str, Any]]] = {}
    for condition in conditions:
        sample_id = condition.get("linked_sample_id")
        if sample_id:
            by_sample.setdefault(str(sample_id), []).append(condition)
    for sample in samples:
        linked = by_sample.get(str(sample.get("sample_id")), [])
        fields = {str(item.get("field")) for item in linked if item.get("field")}
        if sample.get("formula"):
            fields.add("material_formula")
        if sample.get("sample_name"):
            fields.add("sample_name")
        preparation = sample.get("preparation") if isinstance(sample.get("preparation"), dict) else {}
        if preparation.get("steps"):
            fields.add("preparation_method")
        sample["missing_fields"] = [
            field for field in _SAMPLE_REQUIRED_FIELDS
            if field not in fields
        ]


def _merge_figures(
    figures: list[dict[str, Any]] | None,
    figure_catalog: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    catalog = [dict(item) for item in (figure_catalog or []) if isinstance(item, dict)]
    analyzed = [dict(item) for item in (figures or []) if isinstance(item, dict)]
    consumed: set[int] = set()
    merged: list[dict[str, Any]] = []
    for base in catalog:
        match_index = None
        for index, item in enumerate(analyzed):
            if index in consumed:
                continue
            if (
                base.get("figure_id")
                and item.get("figure_id") == base.get("figure_id")
            ) or (
                str(base.get("label")) == str(item.get("label"))
                and str(base.get("page")) == str(item.get("page"))
            ):
                match_index = index
                break
        if match_index is None:
            merged.append(base)
            continue
        consumed.add(match_index)
        combined = dict(base)
        combined.update({
            key: value
            for key, value in analyzed[match_index].items()
            if value is not None
        })
        merged.append(combined)
    for index, item in enumerate(analyzed):
        if index not in consumed:
            merged.append(item)
    return merged


def _load_curve_result(
    output_dir: Path | None,
    result_value: Any,
) -> tuple[dict[str, Any] | None, str | None, str | None]:
    path, relative = _resolve_artifact(result_value, output_dir)
    if path is None:
        return None, relative, None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return None, relative, f"{type(exc).__name__}: {exc}"
    if not isinstance(raw, dict):
        return None, relative, "curve_result_not_object"
    extraction = raw.get("extraction") if isinstance(raw.get("extraction"), dict) else {}
    result = extraction.get("result") if isinstance(extraction.get("result"), dict) else None
    if result is None and isinstance(raw.get("result"), dict):
        result = raw["result"]
    if result is None:
        result = raw
    if not isinstance(result, dict):
        return None, relative, "curve_result_missing_result_object"
    return result, relative, None


def _axis_record(
    store: _EvidenceStore,
    *,
    axis_id: str,
    panel_id: str,
    figure_id: str,
    page: int | None,
    panel: dict[str, Any],
    result: dict[str, Any] | None,
    result_relative: str | None,
) -> dict[str, Any]:
    calibration = (
        result.get("calibration")
        if isinstance((result or {}).get("calibration"), dict)
        else {}
    )
    if not calibration and isinstance(panel.get("calibration"), dict):
        calibration = panel["calibration"]
    coordinate_spaces = panel.get("coordinate_spaces")
    if not isinstance(coordinate_spaces, list):
        coordinate_spaces = [panel.get("coordinate_space")] if panel.get("coordinate_space") else []
    coordinate_space = _first_not_none(
        calibration.get("coordinate_space"),
        coordinate_spaces[0] if coordinate_spaces else None,
    )
    calibration_confidence = _clamp_confidence(
        _first_not_none(
            calibration.get("calibration_confidence"),
            panel.get("calibration_confidence"),
        )
    )
    x_quality = calibration.get("x_quality") if isinstance(calibration.get("x_quality"), dict) else {}
    y_quality = calibration.get("y_quality") if isinstance(calibration.get("y_quality"), dict) else {}
    x_detail = calibration.get("x") if isinstance(calibration.get("x"), dict) else {}
    y_detail = calibration.get("y") if isinstance(calibration.get("y"), dict) else {}
    x_kind = str(x_detail.get("kind") or "")
    y_kind = str(y_detail.get("kind") or "")
    x_calibrated = bool(
        calibration.get("x_axis_calibrated")
        or (
            calibration.get("calibrated")
            and x_kind
            and x_kind != "unavailable"
        )
        or any(
            space in {"real", "x_real_y_pixel"}
            for space in coordinate_spaces
        )
    )
    y_calibrated = bool(
        calibration.get("y_axis_calibrated")
        or (
            calibration.get("fully_calibrated")
            and y_kind
            and y_kind != "unavailable"
        )
        or any(space == "real" for space in coordinate_spaces)
    )
    axis_evidence = store.add(
        kind="axis_calibration",
        text=(
            f"coordinate_space={coordinate_space}; "
            f"x_calibrated={x_calibrated}; y_calibrated={y_calibrated}; "
            f"confidence={calibration_confidence}"
        ),
        page=page,
        source_path=result_relative or _safe_relative(panel.get("image"), None),
        figure_id=figure_id,
        panel_id=panel_id,
        extra={"result_available": result is not None},
    )
    return {
        "axis_id": axis_id,
        "panel_id": panel_id,
        "figure_id": figure_id,
        "page": page,
        "coordinate_space": coordinate_space,
        "calibrated": bool(x_calibrated or y_calibrated),
        "calibration_confidence": calibration_confidence,
        "confidence": calibration_confidence if calibration_confidence is not None else 0.50,
        "confidence_kind": CONFIDENCE_KIND,
        "x": {
            "calibrated": x_calibrated,
            "tick_range": calibration.get("x_tick_range"),
            "extent_range": calibration.get("x_extent_range"),
            "plot_left_value": calibration.get("x_plot_left_value"),
            "plot_right_value": calibration.get("x_plot_right_value"),
            "direction": calibration.get("x_direction"),
            "scale_type": (calibration.get("x") or {}).get("kind"),
            "quality_confidence": _clamp_confidence(x_quality.get("confidence")),
        },
        "y": {
            "calibrated": y_calibrated,
            "tick_range": calibration.get("y_tick_range"),
            "extent_range": calibration.get("y_extent_range"),
            "plot_top_value": calibration.get("y_plot_top_value"),
            "plot_bottom_value": calibration.get("y_plot_bottom_value"),
            "direction": calibration.get("y_direction"),
            "scale_type": (calibration.get("y") or {}).get("kind"),
            "quality_confidence": _clamp_confidence(y_quality.get("confidence")),
        },
        "evidence_refs": [axis_evidence],
        "source_locations": [{
            "page": page,
            "char_start": None,
            "char_end": None,
            "evidence_ref": axis_evidence,
        }],
        "review_required": bool(
            result is None
            or not (x_calibrated or y_calibrated)
            or (calibration_confidence is not None and calibration_confidence < 0.60)
        ),
    }


def _build_figure_graph(
    store: _EvidenceStore,
    *,
    figures: list[dict[str, Any]],
    output_dir: Path | None,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    caption_records: list[dict[str, Any]] = []
    figure_records: list[dict[str, Any]] = []
    panel_records: list[dict[str, Any]] = []
    axis_records: list[dict[str, Any]] = []
    curve_records: list[dict[str, Any]] = []
    used_figure_ids: set[str] = set()
    used_panel_ids: set[str] = set()

    for figure_index, figure in enumerate(figures, 1):
        page = int(figure["page"]) if figure.get("page") is not None else None
        label = _collapse(figure.get("label") or figure.get("figure_label") or figure_index)
        base_figure_id = _collapse(figure.get("figure_id"))
        if not base_figure_id:
            base_figure_id = f"p{page or 0}_f{label or figure_index}"
        figure_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", base_figure_id)
        if figure_id in used_figure_ids:
            figure_id = f"{figure_id}_{figure_index}"
        used_figure_ids.add(figure_id)
        caption = _collapse(figure.get("caption")) or None
        caption_bbox = _bbox_list(figure.get("caption_bbox_pdf"))
        association = (
            dict(figure.get("caption_association"))
            if isinstance(figure.get("caption_association"), dict)
            else {}
        )
        caption_confidence = _clamp_confidence(association.get("confidence"))
        if caption_confidence is None:
            caption_confidence = 0.75 if caption else 0.0
        caption_ref = store.add(
            kind="figure_caption",
            text=caption,
            page=page,
            section="figure_caption",
            bbox=caption_bbox,
            source_path=_safe_relative(figure.get("image"), output_dir),
            figure_id=figure_id,
            extra={
                "association_method": association.get("method")
                or ("caption_present" if caption else "caption_missing"),
                "gap_points": association.get("gap_points"),
            },
        )
        caption_id = f"caption_{figure_id}"
        caption_records.append({
            "caption_id": caption_id,
            "figure_id": figure_id,
            "page": page,
            "text": caption,
            "bbox_pdf": caption_bbox,
            "association_method": association.get("method")
            or ("caption_present" if caption else "caption_missing"),
            "association_confidence": caption_confidence if caption else None,
            "confidence_kind": "same_page_geometry_heuristic",
            "evidence_refs": [caption_ref] if caption else [],
            "source_locations": [{
                "page": page,
                "bbox": caption_bbox,
                "char_start": None,
                "char_end": None,
                "evidence_ref": caption_ref,
            }] if caption else [],
            "review_required": not bool(caption and caption_bbox),
        })

        figure_bbox = _bbox_list(
            _first_not_none(
                figure.get("render_bbox_pdf"),
                figure.get("bbox"),
            )
        )
        image_relative = _safe_relative(figure.get("image"), output_dir)
        figure_ref = store.add(
            kind="figure_geometry",
            text=caption,
            page=page,
            section="figure",
            bbox=figure_bbox,
            source_path=image_relative,
            figure_id=figure_id,
        )
        raw_panels = figure.get("panels") if isinstance(figure.get("panels"), list) else []
        panel_ids: list[str] = []
        total_curves = 0
        for panel_index, panel in enumerate(raw_panels, 1):
            if not isinstance(panel, dict):
                continue
            panel_data = panel.get("panel") if isinstance(panel.get("panel"), dict) else panel
            raw_panel_id = _collapse(panel_data.get("panel_id") or panel.get("panel_id"))
            panel_id = raw_panel_id or f"{figure_id}_p{panel_index:02d}"
            if panel_id in used_panel_ids:
                panel_id = f"{panel_id}_{figure_index}_{panel_index}"
            used_panel_ids.add(panel_id)
            panel_ids.append(panel_id)
            panel_image = _safe_relative(
                _first_not_none(
                    panel_data.get("image"),
                    panel_data.get("path"),
                    panel.get("panel_image_file"),
                    panel.get("image_file"),
                ),
                output_dir,
            )
            bbox_pixel = panel_data.get("bbox_pixel")
            bbox_normalized = panel_data.get("bbox_normalized")
            bbox_pdf = _bbox_list(panel_data.get("bbox_pdf"))
            bbox_source = panel_data.get("bbox_source")
            bbox_confidence = _clamp_confidence(panel_data.get("bbox_confidence"))
            geometry_complete = bool(bbox_pixel and (bbox_pdf or bbox_normalized))
            panel_ref = store.add(
                kind="panel_geometry" if geometry_complete else "panel_asset",
                text=(
                    f"panel={panel_id}; source={bbox_source}; "
                    f"geometry_complete={geometry_complete}"
                ),
                page=page,
                bbox=bbox_pdf,
                source_path=panel_image,
                figure_id=figure_id,
                panel_id=panel_id,
            )

            result, result_relative, result_error = _load_curve_result(
                output_dir,
                _first_not_none(panel.get("result"), panel.get("result_file")),
            )
            axis_id = f"axis_{panel_id}"
            axis = _axis_record(
                store,
                axis_id=axis_id,
                panel_id=panel_id,
                figure_id=figure_id,
                page=page,
                panel={
                    **panel_data,
                    "image": panel_image,
                    "coordinate_spaces": panel.get("coordinate_spaces")
                    or panel_data.get("coordinate_spaces"),
                    "calibration_confidence": _first_not_none(
                        panel.get("calibration_confidence"),
                        panel_data.get("calibration_confidence"),
                    ),
                },
                result=result,
                result_relative=result_relative,
            )
            axis_records.append(axis)

            raw_curves = result.get("curves") if isinstance(result, dict) else None
            if not isinstance(raw_curves, list):
                raw_curves = panel.get("curves") if isinstance(panel.get("curves"), list) else []
            panel_curve_ids: list[str] = []
            panel_curve_refs: list[str] = []
            for curve_index, curve in enumerate(raw_curves, 1):
                if not isinstance(curve, dict):
                    continue
                curve_id = f"curve_{panel_id}_{curve_index:02d}"
                curve_ref = store.add(
                    kind="curve_tracking",
                    text=(
                        f"curve={curve.get('label') or curve_index}; "
                        f"coordinate_space={curve.get('coordinate_space') or result.get('coordinate_space')}"
                    ),
                    page=page,
                    source_path=result_relative or panel_image,
                    figure_id=figure_id,
                    panel_id=panel_id,
                    curve_id=curve_id,
                )
                pixel_points = curve.get("pixel_points") or curve.get("points") or []
                real_points = curve.get("real_points") or []
                curve_record = {
                    "curve_id": curve_id,
                    "panel_id": panel_id,
                    "figure_id": figure_id,
                    "page": page,
                    "series_index": curve_index - 1,
                    "label": curve.get("label") or f"curve_{curve_index}",
                    "coordinate_space": _first_not_none(
                        curve.get("coordinate_space"),
                        (result or {}).get("coordinate_space"),
                        (panel.get("coordinate_spaces") or [None])[0],
                    ),
                    "pixel_point_count": len(pixel_points) if isinstance(pixel_points, list) else 0,
                    "real_point_count": len(real_points) if isinstance(real_points, list) else 0,
                    "confidence": _clamp_confidence(curve.get("confidence")),
                    "confidence_kind": CONFIDENCE_KIND,
                    "artifact_file": result_relative,
                    "evidence_refs": [curve_ref],
                    "source_locations": [{
                        "page": page,
                        "char_start": None,
                        "char_end": None,
                        "evidence_ref": curve_ref,
                    }],
                    "review_required": bool(
                        result_error
                        or not (pixel_points or real_points)
                        or curve.get("review_required")
                    ),
                }
                curve_records.append(curve_record)
                panel_curve_ids.append(curve_id)
                panel_curve_refs.append(curve_ref)
            total_curves += len(panel_curve_ids)
            declared_curve_count = panel.get("n_curves")
            unresolved_curve_count = 0
            if isinstance(declared_curve_count, int):
                unresolved_curve_count = max(0, declared_curve_count - len(panel_curve_ids))
            panel_records.append({
                "panel_id": panel_id,
                "figure_id": figure_id,
                "page": page,
                "panel_index": panel_index,
                "image": panel_image,
                "bbox_pixel": bbox_pixel,
                "bbox_normalized": bbox_normalized,
                "bbox_pdf": bbox_pdf,
                "bbox_source": bbox_source,
                "bbox_confidence": bbox_confidence,
                "bbox_confidence_kind": panel_data.get("bbox_confidence_kind"),
                "geometry_complete": geometry_complete,
                "chart_family": panel.get("chart_family") or panel_data.get("chart_family"),
                "chart_families": panel.get("chart_families"),
                "classification": panel_data.get("classification"),
                "n_curves": len(panel_curve_ids),
                "declared_curve_count": declared_curve_count,
                "unresolved_curve_count": unresolved_curve_count,
                "coordinate_spaces": panel.get("coordinate_spaces") or [],
                "axis_calibrated": bool(
                    _first_not_none(
                        panel.get("axis_calibrated"),
                        axis.get("calibrated"),
                    )
                ),
                "status": panel.get("status") or panel_data.get("status"),
                "curve_ids": panel_curve_ids,
                "axis_id": axis_id,
                "artifact_error": result_error,
                "evidence_refs": [panel_ref, *panel_curve_refs],
                "source_locations": [{
                    "page": page,
                    "bbox": bbox_pdf,
                    "char_start": None,
                    "char_end": None,
                    "evidence_ref": panel_ref,
                }],
                "confidence": bbox_confidence if bbox_confidence is not None else 0.50,
                "confidence_kind": CONFIDENCE_KIND,
                "review_required": bool(
                    not geometry_complete
                    or unresolved_curve_count
                    or result_error
                    or panel.get("review_required")
                    or panel.get("status") not in {None, "ok"}
                ),
            })

        figure_panel_confidences = [
            float(item.get("confidence"))
            for item in panel_records
            if item.get("figure_id") == figure_id
            and item.get("confidence") is not None
        ]
        confidence_values = [
            value for value in [
                caption_confidence if caption else None,
                *figure_panel_confidences,
            ] if value is not None
        ]
        figure_records.append({
            "figure_id": figure_id,
            "label": label,
            "page": page,
            "caption_id": caption_id if caption else None,
            "caption": caption,
            "image": image_relative,
            "bbox_pdf": figure_bbox,
            "caption_bbox_pdf": caption_bbox,
            "image_bbox_pdf": _bbox_list(figure.get("image_bbox_pdf")),
            "page_width": figure.get("page_width"),
            "page_height": figure.get("page_height"),
            "page_coordinate_system": figure.get("page_coordinate_system"),
            "figure_image_size": figure.get("figure_image_size"),
            "chart_family": figure.get("chart_family"),
            "chart_families": figure.get("chart_families") or [],
            "status": figure.get("status") or figure.get("analysis_status"),
            "panel_ids": panel_ids,
            "panel_count": len(panel_ids),
            "curve_count": total_curves,
            "evidence_refs": list(dict.fromkeys([
                figure_ref,
                *([caption_ref] if caption else []),
            ])),
            "source_locations": [
                {"page": page, "bbox": figure_bbox, "evidence_ref": figure_ref},
                *([{"page": page, "bbox": caption_bbox, "evidence_ref": caption_ref}] if caption else []),
            ],
            "confidence": (
                round(min(confidence_values), 4) if confidence_values else 0.40
            ),
            "confidence_kind": CONFIDENCE_KIND,
            "review_required": bool(
                not figure_bbox
                or not caption
                or figure.get("review_required")
                or any(
                    item.get("review_required")
                    for item in panel_records
                    if item.get("figure_id") == figure_id
                )
            ),
        })
    return caption_records, figure_records, panel_records, axis_records, curve_records


def build_paper_experiment_graph(
    *,
    paper_id: str,
    source: dict[str, Any] | None,
    metadata: dict[str, Any] | None,
    summary: dict[str, Any] | None,
    sections: list[dict[str, Any]] | None,
    page_text: list[dict[str, Any]] | None,
    figures: list[dict[str, Any]] | None = None,
    figure_catalog: list[dict[str, Any]] | None = None,
    paper_brief: dict[str, Any] | None = None,
    recipe: dict[str, Any] | None = None,
    output_dir: str | Path | None = None,
    generated_at: str | None = None,
) -> dict[str, Any]:
    """Build the source-grounded paper experiment graph described above."""

    metadata = metadata if isinstance(metadata, dict) else {}
    summary = summary if isinstance(summary, dict) else {}
    pages = _normalize_pages(page_text)
    root = Path(output_dir).expanduser().resolve() if output_dir else None
    source_data = source if isinstance(source, dict) else {}
    source_filename = _collapse(source_data.get("filename")) or None
    source_sha256 = str(source_data.get("sha256") or "") or None
    store = _EvidenceStore()
    recipe_value = _recipe_value(recipe)

    authors = metadata.get("authors")
    if not isinstance(authors, list) or not authors:
        authors = [metadata.get("author")] if metadata.get("author") else []
    paper = {
        "paper_id": str(paper_id or source_sha256 or "unknown"),
        "title": metadata.get("title"),
        "authors": authors,
        "journal": metadata.get("journal") or metadata.get("container_title"),
        "year": metadata.get("year"),
        "doi": metadata.get("doi"),
        "keywords": metadata.get("keywords") or [],
        "abstract": summary.get("abstract") or metadata.get("abstract"),
        "page_count": metadata.get("pages") or len(pages),
        "source": {
            "filename": source_filename,
            "sha256": source_sha256,
            "size_bytes": source_data.get("size_bytes"),
            "backend": source_data.get("backend"),
        },
    }
    metadata_values = {
        "title": paper.get("title"),
        "authors": paper.get("authors"),
        "journal": paper.get("journal"),
        "year": paper.get("year"),
        "doi": paper.get("doi"),
        "abstract": paper.get("abstract"),
        "keywords": paper.get("keywords"),
    }
    metadata_provenance = _metadata_evidence(
        store,
        pages,
        metadata_values,
        source_path=source_filename,
        source_sha256=source_sha256,
    )

    materials, material_by_formula = _build_materials(
        store,
        pages,
        paper_brief=paper_brief,
        recipe=recipe_value,
        source_path=source_filename,
        source_sha256=source_sha256,
    )
    samples, recipe_conditions, sample_id, _evidence_map = _build_recipe_sample(
        store,
        recipe_value,
        material_by_formula=material_by_formula,
        page_count=paper.get("page_count"),
    )
    if samples and sample_id:
        sample = samples[0]
        sample_material_id = sample.get("material_id")
        material = next(
            (
                item for item in materials
                if item.get("material_id") == sample_material_id
            ),
            None,
        )
        if material:
            combined_refs = list(dict.fromkeys([
                *(sample.get("evidence_refs") or []),
                *(material.get("evidence_refs") or []),
            ]))
            sample["evidence_refs"] = combined_refs
            existing_locations = sample.get("source_locations") or []
            existing_refs = {
                item.get("evidence_ref")
                for item in existing_locations
                if isinstance(item, dict)
            }
            sample["source_locations"] = [
                *existing_locations,
                *[
                    item for item in material.get("source_locations") or []
                    if item.get("evidence_ref") not in existing_refs
                ],
            ]
            if combined_refs:
                sample["review_required"] = bool(
                    (recipe_value or {}).get("review_required")
                )
    conditions = _build_conditions(
        store,
        pages,
        paper_brief=paper_brief,
        samples=samples,
        recipe_conditions=recipe_conditions,
        source_path=source_filename,
        source_sha256=source_sha256,
    )
    _compute_sample_missing_fields(samples, conditions)

    merged_figures = _merge_figures(figures, figure_catalog)
    captions, figure_records, panels, axes, curves = _build_figure_graph(
        store,
        figures=merged_figures,
        output_dir=root,
    )

    relations: list[dict[str, Any]] = []

    def add_relation(
        relation_type: str,
        source_id: str | None,
        target_id: str | None,
        *,
        evidence_refs: list[str] | None = None,
        confidence: float | None = None,
        linkage_basis: str,
        review_required: bool = False,
    ) -> None:
        if not source_id or not target_id:
            return
        relations.append({
            "relation_id": f"rel_{len(relations) + 1:04d}",
            "type": relation_type,
            "source_id": source_id,
            "target_id": target_id,
            "evidence_refs": list(dict.fromkeys(evidence_refs or [])),
            "confidence": confidence,
            "confidence_kind": CONFIDENCE_KIND if confidence is not None else None,
            "linkage_basis": linkage_basis,
            "review_required": review_required,
        })

    paper_node_id = f"paper:{paper['paper_id']}"
    for material in materials:
        add_relation(
            "paper_mentions_material",
            paper_node_id,
            f"material:{material['material_id']}",
            evidence_refs=material.get("evidence_refs"),
            confidence=material.get("confidence"),
            linkage_basis="explicit_formula_or_material_type_in_text",
            review_required=material.get("review_required", False),
        )
    for sample in samples:
        if sample.get("material_id"):
            add_relation(
                "material_has_sample",
                f"material:{sample['material_id']}",
                f"sample:{sample['sample_id']}",
                evidence_refs=sample.get("evidence_refs"),
                confidence=sample.get("confidence"),
                linkage_basis="recipe_target_formula_exact_match",
                review_required=bool(sample.get("review_required")),
            )
    for condition in conditions:
        if condition.get("linked_sample_id"):
            add_relation(
                "sample_has_condition",
                f"sample:{condition['linked_sample_id']}",
                f"condition:{condition['condition_id']}",
                evidence_refs=condition.get("evidence_refs"),
                confidence=condition.get("confidence"),
                linkage_basis=condition.get("linkage_status") or "linked",
                review_required=condition.get("review_required", False),
            )
        else:
            add_relation(
                "paper_reports_condition",
                paper_node_id,
                f"condition:{condition['condition_id']}",
                evidence_refs=condition.get("evidence_refs"),
                confidence=condition.get("confidence"),
                linkage_basis=condition.get("linkage_status") or "paper_level",
                review_required=condition.get("review_required", False),
            )
    for caption in captions:
        add_relation(
            "figure_has_caption",
            f"figure:{caption['figure_id']}",
            f"caption:{caption['caption_id']}",
            evidence_refs=caption.get("evidence_refs"),
            confidence=caption.get("association_confidence"),
            linkage_basis=caption.get("association_method") or "caption_binding",
            review_required=caption.get("review_required", False),
        )
    for figure in figure_records:
        add_relation(
            "paper_contains_figure",
            paper_node_id,
            f"figure:{figure['figure_id']}",
            evidence_refs=figure.get("evidence_refs"),
            confidence=figure.get("confidence"),
            linkage_basis="same_page_figure_caption_and_geometry",
            review_required=figure.get("review_required", False),
        )
        for panel_id in figure.get("panel_ids") or []:
            add_relation(
                "figure_contains_panel",
                f"figure:{figure['figure_id']}",
                f"panel:{panel_id}",
                evidence_refs=next(
                    (item.get("evidence_refs") for item in panels if item.get("panel_id") == panel_id),
                    [],
                ),
                confidence=next(
                    (item.get("bbox_confidence") for item in panels if item.get("panel_id") == panel_id),
                    None,
                ),
                linkage_basis="panel_segmentation_on_figure_crop",
                review_required=next(
                    (
                        bool(item.get("review_required"))
                        for item in panels
                        if item.get("panel_id") == panel_id
                    ),
                    False,
                ),
            )
    for panel in panels:
        add_relation(
            "panel_has_axis",
            f"panel:{panel['panel_id']}",
            f"axis:{panel['axis_id']}",
            evidence_refs=next(
                (item.get("evidence_refs") for item in axes if item.get("axis_id") == panel.get("axis_id")),
                [],
            ),
            confidence=next(
                (item.get("confidence") for item in axes if item.get("axis_id") == panel.get("axis_id")),
                None,
            ),
            linkage_basis="curve_result_calibration_for_panel",
            review_required=next(
                (
                    bool(item.get("review_required"))
                    for item in axes
                    if item.get("axis_id") == panel.get("axis_id")
                ),
                False,
            ),
        )
        for curve_id in panel.get("curve_ids") or []:
            curve = next((item for item in curves if item.get("curve_id") == curve_id), {})
            add_relation(
                "panel_has_curve",
                f"panel:{panel['panel_id']}",
                f"curve:{curve_id}",
                evidence_refs=curve.get("evidence_refs"),
                confidence=curve.get("confidence"),
                linkage_basis="curve_artifact_panel_id",
                review_required=bool(curve.get("review_required")),
            )

    all_records = [
        *materials,
        *samples,
        *conditions,
        *captions,
        *figure_records,
        *panels,
        *axes,
        *curves,
    ]
    evidence_ids = {item["evidence_id"] for item in store.items}
    records_without_evidence = [
        str(
            record.get("condition_id")
            or record.get("material_id")
            or record.get("sample_id")
            or record.get("caption_id")
            or record.get("figure_id")
            or record.get("panel_id")
            or record.get("axis_id")
            or record.get("curve_id")
            or "unknown"
        )
        for record in all_records
        if not record.get("evidence_refs")
        or any(ref not in evidence_ids for ref in record.get("evidence_refs") or [])
    ]
    traceable_count = len(all_records) - len(records_without_evidence)
    review_reasons: list[str] = []
    if any(item.get("review_required") for item in figure_records):
        review_reasons.append("figure_or_caption_requires_review")
    if any(item.get("review_required") for item in panels):
        review_reasons.append("panel_geometry_or_curve_mapping_requires_review")
    if any(item.get("review_required") for item in axes):
        review_reasons.append("axis_calibration_requires_review")
    if any(item.get("review_required") for item in curves):
        review_reasons.append("curve_artifact_requires_review")
    if any(item.get("review_required") for item in materials):
        review_reasons.append("material_without_text_evidence")
    if any(item.get("review_required") for item in samples):
        review_reasons.append("recipe_sample_requires_review")
    if any(item.get("review_required") for item in conditions):
        review_reasons.append("condition_without_traceable_evidence")

    sample_field_coverage = [
        {
            "sample_id": sample.get("sample_id"),
            "present_fields": [
                field for field in _SAMPLE_REQUIRED_FIELDS
                if field not in (sample.get("missing_fields") or [])
            ],
            "missing_fields": sample.get("missing_fields") or [],
        }
        for sample in samples
    ]
    metadata_missing = [
        field for field, value in metadata_values.items()
        if not value
    ]
    graph = {
        "schema_version": SCHEMA_VERSION,
        "generated_by": GENERATOR,
        "generated_at": generated_at or _utc_now(),
        "paper": paper,
        "metadata_provenance": metadata_provenance,
        "materials": materials,
        "samples": samples,
        "conditions": conditions,
        "captions": captions,
        "figures": figure_records,
        "panels": panels,
        "axes": axes,
        "curves": curves,
        "relations": relations,
        "evidence": store.items,
        "coverage": {
            "record_counts": {
                "materials": len(materials),
                "samples": len(samples),
                "conditions": len(conditions),
                "captions": len(captions),
                "figures": len(figure_records),
                "panels": len(panels),
                "axes": len(axes),
                "curves": len(curves),
                "relations": len(relations),
                "evidence": len(store.items),
            },
            "metadata_present_fields": [
                field for field, value in metadata_values.items()
                if value
            ],
            "metadata_missing_fields": metadata_missing,
            "sample_field_coverage": sample_field_coverage,
            "traceable_record_count": traceable_count,
            "total_record_count": len(all_records),
            "records_without_evidence": records_without_evidence,
            "source_traceability_ratio": (
                round(traceable_count / len(all_records), 6)
                if all_records else 1.0
            ),
            "source_traceability_note": (
                "Structural provenance ratio only; it is not extraction accuracy."
            ),
            "condition_field_counts": _condition_field_counts(conditions),
            "geometry_complete_panels": sum(
                1 for item in panels if item.get("geometry_complete")
            ),
            "panels_with_geometry": sum(
                1 for item in panels if item.get("geometry_complete")
            ),
        },
        "missing_fields": {
            "metadata": metadata_missing,
            "samples": sample_field_coverage,
        },
        "status": "ready_with_review_flags" if review_reasons else "ok",
        "review_required": bool(review_reasons),
        "review_reasons": list(dict.fromkeys(review_reasons)),
        "limitations": [
            "字段缺失时保持为空，不使用语言模型补齐。",
            "关联置信度为规则或几何启发式分数，不是校准后的科学正确率。",
            "Figure、Caption、Panel 关系来自同一页面几何与本地切分链路，仍需人工复核。",
            "没有独立人工金标准时，来源可追溯率不能当作解析准确率。",
        ],
    }
    return graph


def _condition_field_counts(conditions: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for condition in conditions:
        field = str(condition.get("field") or "unknown")
        counts[field] = counts.get(field, 0) + 1
    return dict(sorted(counts.items()))


__all__ = [
    "CONFIDENCE_KIND",
    "GENERATOR",
    "SCHEMA_VERSION",
    "build_paper_experiment_graph",
]
