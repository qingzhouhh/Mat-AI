"""Rule-first PDF recipe and process extraction with ELN-ready draft output.

The extractor is intentionally conservative: it preserves page-level evidence,
never auto-writes ELN records, and marks every output as a draft requiring
human review. An LLM can refine the draft later, but deterministic rules and
unit/formula validation remain the source of record.
"""
# ##20261215 qing.zhou [PROJECT-ONLY] [OFFICIAL-DIFF]
# Official MatCurvs stops at chart pixels. This module adds PDF recipe/process
# drafting and an auditable bridge to the existing SQLite ELN.
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

from pymatgen.core import Composition


SCHEMA_VERSION = "materials-agent/recipe-draft/v1"
_FORMULA_TOKEN = re.compile(r"(?<![A-Za-z])((?:[A-Z][a-z]?\d*)+)(?![A-Za-z])")
_FORMULA_STOPWORDS = {
    "A", "I", "In", "At", "As", "On", "Of", "The", "This", "Table",
    "Figure", "Fig", "Section", "Experimental", "Supporting", "Information",
    "Materials", "Methods", "Results", "Discussion", "Conclusion", "Sample",
    "Apparatus", "Chemicals", "Reagents", "Procedure", "Synthesis",
}
_AMOUNT_RE = re.compile(
    r"(?P<amount>\d+(?:\.\d+)?)\s*"
    r"(?P<unit>mg|g|kg|mmol|mol|m[lL]|µL|μL|uL|wt%|at%|mol%)\b"
    r"(?:\s+of)?\s+"
    r"(?P<name>[A-Za-z][A-Za-z0-9@/_().\-]{0,40})",
    re.IGNORECASE,
)
_OPERATION_PATTERNS = [
    (re.compile(r"\bball[\s-]*mill(?:ed|ing)?\b", re.I), "ball_milling"),
    (re.compile(r"\bmill(?:ed|ing)?\b", re.I), "milling"),
    (re.compile(r"\bcalcin(?:ed|ing|ation)?\b", re.I), "calcination"),
    (re.compile(r"\banneal(?:ed|ing|s)?\b", re.I), "annealing"),
    (re.compile(r"\bsinter(?:ed|ing)?\b", re.I), "sintering"),
    (re.compile(r"\bfreeze[-\s]*dr(?:ied|ying|y)\b", re.I), "freeze_drying"),
    (re.compile(r"\bdr(?:ied|ying|y)\b", re.I), "drying"),
    (re.compile(r"\bhydrotherm(?:al|ally)\b", re.I), "hydrothermal"),
    (re.compile(r"\bheat(?:ed|ing)?\b|\bthermal treatment\b", re.I), "heating"),
    (re.compile(r"\bstir(?:red|ring)?\b", re.I), "stirring"),
    (re.compile(r"\bwash(?:ed|ing)?\b", re.I), "washing"),
    (re.compile(r"\bcentrifug(?:ed|ation|ing)\b", re.I), "centrifugation"),
    (re.compile(r"\bevaporat(?:ed|ion|ing)\b", re.I), "evaporation"),
    (re.compile(r"\bsonicat(?:ed|ion|ing)\b", re.I), "sonication"),
    (re.compile(r"\bdispers(?:ed|ing|ion)\b", re.I), "dispersion"),
    (re.compile(r"\bcool(?:ed|ing)?\b", re.I), "cooling"),
    (re.compile(r"\bpress(?:ed|ing)?\b", re.I), "pressing"),
    (re.compile(r"\bcoat(?:ed|ing)?\b", re.I), "coating"),
    (re.compile(r"\bmix(?:ed|ing)?\b", re.I), "mixing"),
    (re.compile(r"\bdissolv(?:ed|ing|e)\b", re.I), "dissolution"),
    (re.compile(r"\baged|aging\b", re.I), "aging"),
]
_SOLVENTS = {
    "deionized water": "deionized_water",
    "distilled water": "distilled_water",
    "ethanol": "ethanol",
    "methanol": "methanol",
    "isopropanol": "isopropanol",
    "isopropyl alcohol": "isopropanol",
    "acetone": "acetone",
    "nmp": "NMP",
    "n-methyl-2-pyrrolidone": "NMP",
    "dmf": "DMF",
    "dimethylformamide": "DMF",
    "water": "water",
}
_ATMOSPHERE_RE = re.compile(
    r"\b(Ar/H2|H2/Ar|argon|nitrogen|oxygen|hydrogen|air|vacuum|N2|O2|H2|Ar)\b",
    re.IGNORECASE,
)
_EXPERIMENTAL_HEADING_RE = re.compile(
    r"(?im)^\s*(?:\d+(?:\.\d+)*\s*)?"
    r"(experimental(?:\s+section)?|materials?\s+and\s+methods?|"
    r"synthesis|preparation|methods?|实验部分|制备|合成)\s*$"
)
_EXPERIMENTAL_HINT_RE = re.compile(
    r"\b(synthesi[sz]ed|prepared|ball[\s-]*mill|calcin|anneal|sinter|"
    r"hydrothermal|dissolved|dried|heated|stirred|precursor|solvent)\b|"
    r"合成|制备|煅烧|球磨|水热|干燥|退火|前驱体",
    re.IGNORECASE,
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _normalize_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", str(text or ""))
    return re.sub(r"[ \t]+", " ", normalized).strip()


def _valid_formula(token: str) -> str | None:
    value = str(token or "").strip()
    if not value or value in _FORMULA_STOPWORDS or len(value) > 30:
        return None
    if not re.fullmatch(r"(?:[A-Z][a-z]?\d*)+", value):
        return None
    has_digit = any(ch.isdigit() for ch in value)
    element_symbols = re.findall(r"[A-Z][a-z]?", value)
    if len(element_symbols) < 2 and not has_digit:
        return None
    try:
        composition = Composition(value)
    except Exception:
        return None
    if len(composition.elements) == 0:
        return None
    return composition.reduced_formula


def _formula_candidates(text: str) -> list[dict[str, Any]]:
    counts: dict[str, int] = {}
    for match in _FORMULA_TOKEN.finditer(_normalize_text(text)):
        formula = _valid_formula(match.group(1))
        if formula:
            counts[formula] = counts.get(formula, 0) + 1
    return [
        {"formula": formula, "count": count}
        for formula, count in sorted(
            counts.items(),
            key=lambda item: (-item[1], -len(item[0]), item[0]),
        )
    ]


def _target_formula_from_text(text: str) -> str | None:
    """Prefer the material being synthesized over precursor formulas."""
    patterns = [
        r"(?<![A-Za-z])([A-Z][A-Za-z0-9]+)\s+(?:was|were)\s+(?:synthesi[sz]ed|prepared|obtained|fabricated)",
        r"(?:synthesis|preparation|fabrication)\s+of\s+([A-Z][A-Za-z0-9]+)",
    ]
    for pattern in patterns:
        for match in re.finditer(pattern, text):
            formula = _valid_formula(match.group(1))
            if formula:
                return formula
    return None


def _operation_name(phrase: str) -> str:
    lowered = phrase.lower()
    if "freeze" in lowered and "dr" in lowered:
        return "freeze_drying"
    for pattern, name in _OPERATION_PATTERNS:
        if pattern.search(phrase):
            return name
    return "process_step"


def _operation_spans(sentence: str) -> list[dict[str, Any]]:
    spans: list[dict[str, Any]] = []
    for pattern, name in _OPERATION_PATTERNS:
        for match in pattern.finditer(sentence):
            spans.append({
                "start": match.start(),
                "end": match.end(),
                "phrase": match.group(0),
                "operation": name,
            })
    spans.sort(key=lambda item: (item["start"], item["end"]))
    deduped: list[dict[str, Any]] = []
    for item in spans:
        if deduped and item["start"] < deduped[-1]["end"]:
            continue
        deduped.append(item)
    return deduped


def _process_clauses(sentence: str) -> list[str]:
    """Split a process sentence into operation-sized clauses.

    Comma/semicolon and ``and`` boundaries are the usual paper style, e.g.
    "ball-milled for 4 h, dried at 80 C for 2 h, and annealed ...".
    """
    parts = re.split(r"[,;]\s*(?:and\s+)?|\s+and\s+", sentence)
    return [part.strip(" ,;") for part in parts if len(part.strip(" ,;")) >= 4]


def _temperature(clause: str, operation: str) -> tuple[float | None, list[float] | None]:
    range_match = re.search(
        r"(-?\d+(?:\.\d+)?)\s*(?:-|–|~|to)\s*(-?\d+(?:\.\d+)?)\s*"
        r"(?:°\s*C|℃|deg(?:ree)?s?\s*C)\b",
        clause,
        re.IGNORECASE,
    )
    if range_match:
        values = sorted((float(range_match.group(1)), float(range_match.group(2))))
        return None, values
    match = re.search(
        r"(-?\d+(?:\.\d+)?)\s*(?:°\s*C|℃|deg(?:ree)?s?\s*C)\b",
        clause,
        re.IGNORECASE,
    )
    if match is None and operation in {
        "heating", "annealing", "calcination", "sintering", "hydrothermal", "drying"
    }:
        match = re.search(r"(-?\d+(?:\.\d+)?)\s*C\b", clause)
    return (float(match.group(1)) if match else None), None


def _duration_minutes(clause: str) -> float | None:
    match = re.search(
        r"(\d+(?:\.\d+)?)\s*(h|hr|hrs|hour|hours|min|mins|minute|minutes|s|sec|seconds)\b",
        clause,
        re.IGNORECASE,
    )
    if not match:
        return None
    value = float(match.group(1))
    unit = match.group(2).lower()
    if unit in {"s", "sec", "seconds"}:
        return round(value / 60.0, 6)
    if unit in {"h", "hr", "hrs", "hour", "hours"}:
        return round(value * 60.0, 6)
    return round(value, 6)


def _atmosphere(clause: str) -> str | None:
    match = _ATMOSPHERE_RE.search(clause)
    if not match:
        return None
    value = match.group(1).lower()
    if value == "argon":
        return "Ar"
    if value == "nitrogen":
        return "N2"
    if value == "oxygen":
        return "O2"
    if value == "hydrogen":
        return "H2"
    if value in {"n2", "o2", "h2", "ar"}:
        return value.upper()
    if value in {"ar/h2", "h2/ar"}:
        return "H2/Ar"
    return value


def _solvents(text: str) -> list[str]:
    found = []
    for label, canonical in _SOLVENTS.items():
        if re.search(rf"\b{re.escape(label)}\b", text, re.IGNORECASE):
            if canonical not in found:
                found.append(canonical)
    return found


def _canonical_solvent(name: str) -> str | None:
    """Map a captured material name to the canonical solvent label."""
    return _SOLVENTS.get(str(name or "").strip().lower())


def _same_formula(left: str | None, right: str | None) -> bool:
    """Compare formulas after pymatgen reduction when both sides are formulas."""
    left_value = _valid_formula(left or "")
    right_value = _valid_formula(right or "")
    return bool(left_value and right_value and left_value.lower() == right_value.lower())


def _normalize_unit(unit: str) -> str:
    value = str(unit or "").strip()
    mapping = {
        "ml": "mL", "ML": "mL", "ul": "uL", "µl": "uL", "μl": "uL",
        "l": "L", "g": "g", "mg": "mg", "kg": "kg", "mol": "mol",
        "mmol": "mmol", "wt%": "wt%", "at%": "at%", "mol%": "mol%",
    }
    return mapping.get(value, mapping.get(value.lower(), value))


def _sentences(text: str) -> list[str]:
    cleaned = re.sub(r"\s+", " ", _normalize_text(text))
    parts = re.split(r"(?<=[.!?。；;])\s+", cleaned)
    return [part.strip() for part in parts if len(part.strip()) >= 12]


def _page_blocks(pdf_path: Path, max_pages: int | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    import pymupdf

    pages: list[dict[str, Any]] = []
    with pymupdf.open(pdf_path) as document:
        metadata = dict(document.metadata or {})
        limit = min(len(document), int(max_pages)) if max_pages else len(document)
        for index in range(limit):
            text = _normalize_text(document[index].get_text("text"))
            pages.append({"page": index + 1, "text": text})
    return pages, metadata


def _evidence_add(
    evidence: list[dict[str, Any]],
    seen: set[tuple[int, str]],
    *,
    page: int,
    section: str,
    text: str,
    source_sha256: str,
    kind: str,
) -> str:
    key = (int(page), text[:400])
    if key in seen:
        for item in evidence:
            if (int(item["page"]), item["text"][:400]) == key:
                return item["evidence_id"]
    evidence_id = f"ev_{len(evidence) + 1:03d}"
    seen.add(key)
    evidence.append({
        "evidence_id": evidence_id,
        "kind": kind,
        "page": int(page),
        "section": section,
        "text": text[:1200],
        "source_sha256": source_sha256,
    })
    return evidence_id


def extract_recipe_from_pdf(
    pdf_path: str,
    *,
    max_pages: int | None = None,
    output_dir: str | None = None,
) -> dict[str, Any]:
    """Extract a conservative, page-traceable recipe/process draft."""
    source = Path(pdf_path).expanduser().resolve()
    if not source.is_file():
        return {
            "schema_version": SCHEMA_VERSION,
            "status": "error",
            "error": "pdf_not_found",
            "review_required": True,
        }
    raw_bytes = source.read_bytes()
    source_sha = _sha256_bytes(raw_bytes)
    pages, metadata = _page_blocks(source, max_pages=max_pages)
    title = (
        str(metadata.get("title") or "").strip()
        or (pages[0]["text"].splitlines()[0][:240] if pages and pages[0]["text"] else source.stem)
    )
    title_formulas = _formula_candidates(title)
    relevant: list[tuple[int, str, str]] = []
    for page in pages:
        text = page["text"]
        heading_match = _EXPERIMENTAL_HEADING_RE.search(text)
        section = heading_match.group(1) if heading_match else "Method mention"
        for sentence in _sentences(text):
            if (
                _EXPERIMENTAL_HEADING_RE.search(sentence)
                or _EXPERIMENTAL_HINT_RE.search(sentence)
                or _AMOUNT_RE.search(sentence)
            ):
                relevant.append((int(page["page"]), section, sentence))

    explicit_target = _target_formula_from_text(
        " ".join([title, *[item[2] for item in relevant[:40]]])
    )

    evidence: list[dict[str, Any]] = []
    seen_evidence: set[tuple[int, str]] = set()
    precursors: list[dict[str, Any]] = []
    seen_precursors: set[tuple[str, float, str]] = set()
    solvent_details: list[dict[str, Any]] = []
    seen_solvents: set[tuple[str, float, str]] = set()
    steps: list[dict[str, Any]] = []
    all_relevant_text = " ".join(item[2] for item in relevant)

    for page_number, section, sentence in relevant:
        for match in _AMOUNT_RE.finditer(sentence):
            name = match.group("name").strip(".,;:()[]")
            if name.lower() in {"of", "the", "and", "with", "in"}:
                continue
            amount = float(match.group("amount"))
            unit = _normalize_unit(match.group("unit"))
            solvent = _canonical_solvent(name)
            if solvent:
                solvent_key = (solvent.lower(), amount, unit)
                if solvent_key in seen_solvents:
                    continue
                seen_solvents.add(solvent_key)
                evidence_id = _evidence_add(
                    evidence,
                    seen_evidence,
                    page=page_number,
                    section=section,
                    text=sentence,
                    source_sha256=source_sha,
                    kind="solvent",
                )
                solvent_details.append({
                    "name": solvent,
                    "raw_name": name,
                    "amount": amount,
                    "unit": unit,
                    "evidence_ref": evidence_id,
                })
                continue
            if explicit_target and _same_formula(name, explicit_target):
                # The synthesized product may be mentioned next to an amount
                # (e.g. "2 g LiCoO2 was prepared from..."); it is not a precursor.
                continue
            key = (name.lower(), amount, unit)
            if key in seen_precursors:
                continue
            seen_precursors.add(key)
            evidence_id = _evidence_add(
                evidence,
                seen_evidence,
                page=page_number,
                section=section,
                text=sentence,
                source_sha256=source_sha,
                kind="precursor",
            )
            precursors.append({
                "name": name,
                "amount": amount,
                "unit": unit,
                "evidence_ref": evidence_id,
            })

        for clause in _process_clauses(sentence):
            spans = _operation_spans(clause)
            if not spans:
                continue
            for index, span in enumerate(spans):
                next_start = (
                    spans[index + 1]["start"]
                    if index + 1 < len(spans)
                    else len(clause)
                )
                step_clause = clause[span["start"]:next_start].strip(" ,;")
                if index == 0:
                    step_clause = clause[:next_start].strip(" ,;")
                temperature_c, temperature_range_c = _temperature(
                    step_clause,
                    span["operation"],
                )
                duration_min = _duration_minutes(step_clause)
                atmosphere = _atmosphere(step_clause)
                evidence_id = _evidence_add(
                    evidence,
                    seen_evidence,
                    page=page_number,
                    section=section,
                    text=sentence,
                    source_sha256=source_sha,
                    kind="process",
                )
                steps.append({
                    "step": len(steps) + 1,
                    "operation": span["operation"],
                    "temperature_c": temperature_c,
                    "temperature_range_c": temperature_range_c,
                    "duration_min": duration_min,
                    "atmosphere": atmosphere,
                    "raw_clause": step_clause[:600],
                    "evidence_ref": evidence_id,
                })

    relevant_formulas = _formula_candidates(
        " ".join([title, *[item[2] for item in relevant[:40]]])
    )
    precursor_formulas = {
        formula
        for item in precursors
        if (formula := _valid_formula(str(item.get("name") or ""))) is not None
    }
    sample_formula_candidates = [
        item for item in relevant_formulas
        if str(item.get("formula") or "").lower() not in {value.lower() for value in precursor_formulas}
    ]
    sample_formula = (
        explicit_target
        or (title_formulas[0]["formula"] if title_formulas else None)
        or (sample_formula_candidates[0]["formula"] if sample_formula_candidates else None)
    )
    solvents = _solvents(all_relevant_text)
    mixing_methods = sorted({
        step["operation"]
        for step in steps
        if step["operation"] in {"ball_milling", "milling", "stirring", "mixing", "dissolution"}
    })
    warnings: list[str] = []
    if not relevant:
        warnings.append("未定位到明确实验/合成段落；请人工指定页码或补充解析")
    if not precursors:
        warnings.append("未识别到带数量的前驱体或原料")
    if not steps:
        warnings.append("未识别到明确工艺步骤")
    if explicit_target or title_formulas:
        formula_confidence = 0.60
    elif relevant_formulas:
        formula_confidence = 0.35
        warnings.append("目标化学式由正文候选推断，未在标题中确认")
    else:
        formula_confidence = 0.0
        warnings.append("未识别到目标化学式")
    overall_confidence = min(
        0.85,
        0.15
        + (0.20 if sample_formula else 0.0)
        + (0.20 if precursors else 0.0)
        + (0.20 if steps else 0.0)
        + (0.10 if evidence else 0.0),
    )
    draft = {
        "schema_version": SCHEMA_VERSION,
        "status": "draft",
        "review_required": True,
        "source": {
            "file": str(source),
            "sha256": source_sha,
            "pages": len(pages),
            "title": title or None,
            "author": str(metadata.get("author") or "").strip() or None,
        },
        "sample": {
            "name": title[:160] if title else None,
            "formula": sample_formula,
            "formula_candidates": sample_formula_candidates[:10],
            "confidence": formula_confidence,
        },
        "recipe": {
            "precursors": precursors,
            "solvent": solvents[0] if len(solvents) == 1 else None,
            "solvents": solvents,
            "solvent_details": solvent_details,
            "mixing_method": mixing_methods[0] if len(mixing_methods) == 1 else None,
            "mixing_methods": mixing_methods,
        },
        "process": {
            "steps": steps,
        },
        "evidence": evidence,
        "confidence": {
            "overall": round(overall_confidence, 4),
            "sample_formula": formula_confidence,
        },
        "warnings": warnings,
        "extractor": {
            "name": "rule_plus_pymatgen",
            "llm_used": False,
            "note": "规则抽取是可审计草稿；后续可接 LLM 仅做字段补全，不替代证据与人工审核",
        },
    }
    if output_dir:
        destination = Path(output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        output_path = destination / "recipe_draft.json"
        output_path.write_text(
            json.dumps(draft, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        draft["output_file"] = str(output_path)
    return draft


def draft_to_eln_record(
    draft: dict[str, Any],
    *,
    project_id: str = "TODO_PROJECT",
    sample_id: str = "TODO_SAMPLE",
    operator: str | None = None,
) -> dict[str, Any]:
    """Build the exact payload accepted by ``record_experiment`` without writing."""
    if str(draft.get("schema_version")) != SCHEMA_VERSION:
        raise ValueError(f"expected schema_version={SCHEMA_VERSION}")
    return {
        "project_id": str(project_id or "TODO_PROJECT"),
        "sample_id": str(sample_id or "TODO_SAMPLE"),
        "title": str((draft.get("sample") or {}).get("name") or "PDF recipe draft")[:240],
        "status": "planned",
        "formula": (draft.get("sample") or {}).get("formula"),
        "recipe": draft.get("recipe") or {},
        "process": draft.get("process") or {},
        "result": {
            "source_recipe_draft": {
                "schema_version": draft.get("schema_version"),
                "source": draft.get("source"),
                "confidence": draft.get("confidence"),
                "warnings": draft.get("warnings") or [],
            },
            "review_required": True,
        },
        "evidence": draft.get("evidence") or [],
        "operator": operator,
        "parent_experiment_id": None,
        "measurements": [],
        "idempotency_key": None,
    }
