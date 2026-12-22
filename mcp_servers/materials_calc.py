"""材料计算工具 —— 真实可算的轻量工具 + 重量级工具的接口封装。

分层原则（"工具归工具"）：
  - 本模块只负责"计算并返回结构化结果"，不碰 LLM 推理（agent/）、不碰数据索引（retriever/）
  - 每个工具返回统一结构：{tool, params, result, source, caveat}
  - 真实工具标注 engine=pymatgen/ase/opencv；接口封装标注 engine=interface（明确 caveat）

工具清单：
  1. analyze_structure    - 真实：化学式→成分/摩尔质量/元素分数（pymatgen）
  2. build_crystal        - 真实：常见晶体结构builder（ASE）
  3. predict_xrd_peaks    - 真实：简单结构的 XRD 峰位模拟（pymatgen）
  4. analyze_image        - 真实：显微图像晶粒/颗粒统计（OpenCV）
  5. detect_image_type    - 真实：识别材料图片类型（显微图/XRD谱/光谱）→决定路由
  6. analyze_xrd_image    - 真实：从 XRD 谱图图片提取峰位（OpenCV）
  7. dft_estimate         - 接口封装：VASP/DFT 任务描述生成（不真算）
  8. md_interface         - 接口封装：XMD/ASE-MD 参数模板（不真算）

图片输入链路：用户上传图片 → detect_image_type 判定类型 → 路由到
  analyze_image（显微图）或 analyze_xrd_image（XRD谱图）→ 结果作为证据进入 Agent。

用法：
  python mcp_servers/materials_calc.py demo       # 自测所有工具
"""
# ##20261212 qing.zhou [OFFICIAL-DIFF]
# analyze_curve_file、单位/电荷/配方 validator 和统一 ToolResultEnvelope 是
# Agent 项目新增，不属于官方 MatCurvs。数据未标定时必须拒绝物理量计算。
from __future__ import annotations

import base64
import csv
import json
import os
import re
import socket
import sys
from pathlib import Path
from typing import Any

from mcp_servers._compat import make_server, register_tools, run_stdio
from agent.service_queue import service_slot

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _ok(tool: str, params: dict, result: Any, engine: str, caveat: str = "") -> dict:
    return {
        "tool": tool,
        "params": params,
        "result": result,
        "source": f"local_engine:{engine}",
        "caveat": caveat,
    }


# ---------- 1. 真实：成分/结构分析（pymatgen）----------
def analyze_structure(formula: str) -> dict:
    """用 pymatgen 解析化学式，返回真实的元素/质量分数/摩尔质量。"""
    from pymatgen.core import Composition

    c = Composition(formula)
    el_amt = c.get_el_amt_dict()
    el_wt = {str(el): round(float(w), 4) for el, w in c.as_weight_dict().items()}
    return _ok(
        "analyze_structure", {"formula": formula},
        {
            "formula": c.formula,
            "molar_mass_g_mol": round(c.weight, 3),
            "elements": list(el_amt.keys()),
            "atomic_fractions": {k: round(v / sum(el_amt.values()), 4) for k, v in el_amt.items()},
            "mass_fractions": el_wt,
        },
        "pymatgen",
    )


# ---------- 1b. 确定性校验：单位、电荷、配方记录 ----------
_DIMENSION_UNIT_ALIASES: dict[str, str] = {
    "amount": "mol",
    "amount_of_substance": "mol",
    "area": "m ** 2",
    "capacitance": "F",
    "capacity": "mAh",
    "charge": "C",
    "concentration": "mol / m ** 3",
    "conductance": "S",
    "current": "A",
    "density": "kg / m ** 3",
    "electric_charge": "C",
    "electric_conductance": "S",
    "electric_potential": "V",
    "electric_resistance": "ohm",
    "energy": "J",
    "force": "N",
    "frequency": "Hz",
    "heat": "J",
    "inductance": "H",
    "length": "m",
    "luminous_intensity": "cd",
    "magnetic_flux": "Wb",
    "magnetic_flux_density": "T",
    "mass": "kg",
    "molar_concentration": "mol / m ** 3",
    "power": "W",
    "pressure": "Pa",
    "resistance": "ohm",
    "specific_capacity": "mAh / g",
    "speed": "m / s",
    "stress": "Pa",
    "temperature": "K",
    "time": "s",
    "velocity": "m / s",
    "voltage": "V",
    "volume": "m ** 3",
    "wavenumber": "1 / m",
    "work": "J",
}


def _resolve_expected_unit(registry: Any, expected_dimension: str) -> Any:
    """Resolve either a human dimension name or a concrete Pint unit expression.

    The public contract historically documented values such as ``energy`` while
    Pint's ``Unit`` constructor accepts concrete units such as ``J`` or ``eV``.
    Keep unit expressions unchanged and map the common scientific dimension
    names to one canonical representative unit. This makes both forms valid
    without weakening dimensionality checks.
    """
    raw = str(expected_dimension or "").strip()
    if not raw:
        raise ValueError("expected_dimension must not be empty")
    alias_key = re.sub(r"[\s-]+", "_", raw.lower()).strip("_")
    unit_expression = _DIMENSION_UNIT_ALIASES.get(alias_key, raw)
    return registry.Unit(unit_expression)


def validate_units(
    value: float,
    unit: str,
    expected_dimension: str,
    target_unit: str | None = None,
) -> dict:
    """Validate a value against a dimension or unit and optionally convert it.

    ``expected_dimension`` accepts common scientific labels such as ``energy``,
    ``length`` or ``specific_capacity`` as well as concrete Pint unit
    expressions such as ``J``, ``eV`` or ``mAh/g``.
    """
    import pint

    registry = pint.UnitRegistry()
    params = {
        "value": value,
        "unit": unit,
        "expected_dimension": expected_dimension,
        "target_unit": target_unit,
    }
    try:
        expected = _resolve_expected_unit(registry, expected_dimension)
        quantity = registry.Quantity(float(value), registry.Unit(unit))
        compatible = quantity.dimensionality == expected.dimensionality
        converted = None
        if target_unit:
            converted = float(quantity.to(target_unit).magnitude)
        return _ok(
            "validate_units",
            params,
            {
                "valid": compatible,
                "input_dimension": str(quantity.dimensionality),
                "expected_dimension": str(expected.dimensionality),
                "si_value": float(quantity.to_base_units().magnitude),
                "si_unit": str(quantity.to_base_units().units),
                "converted_value": converted,
                "converted_unit": target_unit,
            },
            "pint",
            "" if compatible else "单位维度与字段契约不一致",
        )
    except Exception as exc:
        return _ok(
            "validate_units",
            params,
            {"valid": False, "error": f"{type(exc).__name__}: {exc}"},
            "pint",
        )


def validate_charge(
    formula: str,
    oxidation_states: dict[str, float],
    target_charge: float = 0.0,
    tolerance: float = 1e-6,
) -> dict:
    """Check composition parsing and charge neutrality from explicit oxidation states."""
    from pymatgen.core import Composition

    params = {
        "formula": formula,
        "oxidation_states": oxidation_states,
        "target_charge": target_charge,
    }
    try:
        composition = Composition(formula)
        amounts = composition.get_el_amt_dict()
        missing = sorted(set(amounts) - set(oxidation_states))
        unknown = sorted(set(oxidation_states) - set(amounts))
        if missing:
            return _ok(
                "validate_charge",
                params,
                {
                    "valid": False,
                    "missing_oxidation_states": missing,
                    "normalized_formula": composition.formula,
                },
                "pymatgen",
                "所有元素都必须显式给出氧化态；不要依赖模型猜测",
            )
        total_charge = sum(
            float(amount) * float(oxidation_states[element])
            for element, amount in amounts.items()
        )
        valid = abs(total_charge - float(target_charge)) <= float(tolerance)
        return _ok(
            "validate_charge",
            params,
            {
                "valid": valid,
                "normalized_formula": composition.formula,
                "total_charge": round(float(total_charge), 8),
                "target_charge": float(target_charge),
                "unknown_elements": unknown,
                "residual": round(float(total_charge - target_charge), 8),
            },
            "pymatgen",
            "" if valid else "显式氧化态加和不等于目标电荷",
        )
    except Exception as exc:
        return _ok(
            "validate_charge",
            params,
            {"valid": False, "error": f"{type(exc).__name__}: {exc}"},
            "pymatgen",
        )


def validate_recipe_record(record: dict) -> dict:
    """Validate either a legacy recipe extraction or an ELN preview payload.

    Accepted shapes:
      * legacy flat extraction: formula/components/temperature_c/duration_min
      * ``materials-agent/recipe-draft/v1`` ELN preview with nested
        recipe/process/evidence fields

    This is a contract check, not physical recipe verification. It catches
    malformed formulas, negative amounts, impossible temperatures and invalid
    process steps before a human commits anything to the ELN.
    """
    record = record if isinstance(record, dict) else {}
    sample = record.get("sample") if isinstance(record.get("sample"), dict) else {}
    recipe = record.get("recipe") if isinstance(record.get("recipe"), dict) else {}
    process = record.get("process") if isinstance(record.get("process"), dict) else {}
    evidence = record.get("evidence") if isinstance(record.get("evidence"), list) else []
    source = record.get("source") if isinstance(record.get("source"), dict) else {}
    result_payload = record.get("result") if isinstance(record.get("result"), dict) else {}
    draft_result = (
        result_payload.get("source_recipe_draft")
        if isinstance(result_payload.get("source_recipe_draft"), dict)
        else {}
    )
    draft_source = draft_result.get("source") if isinstance(draft_result.get("source"), dict) else {}
    input_shape = (
        "eln_preview"
        if recipe or process or sample or evidence
        else "legacy_flat"
    )

    errors = []
    warnings = []
    formula = str(record.get("formula") or sample.get("formula") or "").strip()
    components = record.get("components")
    if components is None:
        components = []
        for item in recipe.get("precursors") or []:
            if not isinstance(item, dict):
                components.append(item)
                continue
            components.append({
                "name": item.get("name") or item.get("formula"),
                "amount": item.get("amount"),
                "unit": item.get("unit"),
            })
    if not formula:
        errors.append("formula_missing")
    else:
        try:
            from pymatgen.core import Composition

            Composition(formula)
        except Exception as exc:
            errors.append(f"formula_invalid:{type(exc).__name__}")

    fraction_total = 0.0
    fraction_seen = False
    for index, component in enumerate(components):
        if not isinstance(component, dict):
            errors.append(f"component_{index}_not_object")
            continue
        name = str(component.get("name") or component.get("formula") or "").strip()
        if not name:
            errors.append(f"component_{index}_name_missing")
        if component.get("amount") is not None and not str(component.get("unit") or "").strip():
            warnings.append(f"component_{index}_unit_missing")
        for key in ("amount", "fraction", "percentage"):
            if key not in component or component[key] is None:
                continue
            try:
                value = float(component[key])
            except (TypeError, ValueError):
                errors.append(f"component_{index}_{key}_not_numeric")
                continue
            if value < 0:
                errors.append(f"component_{index}_{key}_negative")
            if key == "fraction":
                fraction_seen = True
                fraction_total += value
            elif key == "percentage":
                fraction_seen = True
                fraction_total += value / 100.0

    if fraction_seen and abs(fraction_total - 1.0) > 0.02:
        errors.append(f"component_fractions_sum_{fraction_total:.4f}")

    process_checks = []
    if process.get("steps"):
        for index, step in enumerate(process.get("steps") or []):
            if not isinstance(step, dict):
                errors.append(f"process_{index}_not_object")
                continue
            process_checks.append({
                "scope": f"process_{index}",
                "temperature_c": step.get("temperature_c"),
                "duration_min": step.get("duration_min"),
            })
    else:
        process_checks.append({
            "scope": "record",
            "temperature_c": record.get("temperature_c"),
            "duration_min": record.get("duration_min"),
        })
    for item in process_checks:
        scope = item["scope"]
        temperature_c = item.get("temperature_c")
        if temperature_c is not None:
            try:
                temperature_c = float(temperature_c)
                if temperature_c < -273.15 or temperature_c > 4000:
                    errors.append(f"{scope}_temperature_out_of_physical_range")
            except (TypeError, ValueError):
                errors.append(f"{scope}_temperature_not_numeric")
        duration_min = item.get("duration_min")
        if duration_min is not None:
            try:
                if float(duration_min) <= 0:
                    errors.append(f"{scope}_duration_not_positive")
            except (TypeError, ValueError):
                errors.append(f"{scope}_duration_not_numeric")

    source_span = record.get("source_span") or (
        evidence[0].get("evidence_id") if evidence and isinstance(evidence[0], dict) else None
    )
    source_document = (
        record.get("source_document")
        or source.get("file")
        or source.get("sha256")
        or draft_source.get("file")
        or draft_source.get("sha256")
    )
    if not source_span:
        warnings.append("source_span_missing")
    if not source_document:
        warnings.append("source_document_missing")
    return _ok(
        "validate_recipe_record",
        {"record": record},
        {
            "valid": not errors,
            "errors": errors,
            "warnings": warnings,
            "normalized_fraction_total": round(fraction_total, 6),
            "input_shape": input_shape,
            "accepted_shapes": ["legacy_flat", "eln_preview"],
        },
        "rules/pymatgen",
        "只验证结构、量纲和物理范围；不能替代实验配方的人工复核",
    )


# ---------- 2. 真实：晶体结构构建（ASE）----------
def build_crystal(structure: str = "fcc", element: str = "Cu", a: float = 3.61) -> dict:
    """用 ASE 构建常见晶体，返回真实的晶胞参数。"""
    from ase.build import bulk

    supported = ("fcc", "bcc", "sc", "hcp", "diamond")
    if structure not in supported:
        return _ok("build_crystal", {"structure": structure},
                   {"error": f"unsupported; choose from {supported}"}, "ase")
    atoms = bulk(element, structure, a=a)
    return _ok(
        "build_crystal", {"structure": structure, "element": element, "a": a},
        {
            "n_atoms": len(atoms),
            "cell_lengths_A": [round(float(x), 3) for x in atoms.cell.lengths()],
            "chemical_symbols": list(dict.fromkeys(atoms.get_chemical_symbols())),
            "volume_A3": round(float(atoms.get_volume()), 2),
        },
        "ase",
    )


# ---------- 3. 真实：本地 CIF 物相库 XRD 计算（pymatgen）----------
def _xrd_failure_response(
    *,
    params: dict[str, Any],
    code: str,
    detail: str,
    canonical: str | None,
    candidates: list[dict[str, Any]],
) -> dict[str, Any]:
    from agent.xrd_phase_db import XRDPhaseError, public_phase_catalog

    try:
        supported_formulas = sorted({
            entry["formula"]
            for entry in public_phase_catalog().get("phases", [])
            if entry.get("available")
        })
    except XRDPhaseError:
        supported_formulas = []
    public_candidates = [{
        key: entry.get(key)
        for key in (
            "id",
            "phase",
            "available",
            "source",
            "conditions",
            "space_group",
            "note",
        )
    } for entry in candidates]
    return {
        "tool": "predict_xrd_peaks",
        "status": "needs_review",
        "params": {**params, "canonical_formula": canonical},
        "result": {
            "resolution": code,
            "canonical_formula": canonical,
            "candidate_phases": public_candidates,
            "supported_formulas": supported_formulas,
            "message": detail,
        },
        "source": "local_engine:xrd_phase_db+pymatgen",
        "error": {
            "code": code,
            "detail": detail,
        },
    }


def predict_xrd_peaks(
    formula: str = "NaCl",
    phase: str | None = None,
    a: float | None = None,
    max_two_theta: float = 80.0,
    source: str = "local",
    material_id: str | None = None,
) -> dict:
    """Calculate Cu-Kα XRD from a local CIF or explicitly requested MP structure."""
    from pymatgen.analysis.diffraction.xrd import XRDCalculator
    from pymatgen.core import Lattice, Structure
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    from agent.xrd_phase_db import (
        XRDPhaseError,
        canonical_formula,
        load_local_structure,
        load_materials_project_structure,
        load_phase_catalog,
        resolve_local_phase,
    )

    params = {
        "formula": formula,
        "phase": phase,
        "a": a,
        "max_two_theta": max_two_theta,
        "source": source,
        "material_id": material_id,
        "wavelength": "Cu Kα",
    }
    canonical = canonical_formula(formula)
    if canonical is None:
        return _xrd_failure_response(
            params=params,
            code="invalid_formula",
            detail="无法规范化化学式",
            canonical=None,
            candidates=[],
        )
    source_name = str(source or "local").strip().lower()
    if source_name not in {"local", "materials_project"}:
        return _xrd_failure_response(
            params=params,
            code="unsupported_source",
            detail="source 只能是 local 或 materials_project",
            canonical=canonical,
            candidates=[],
        )
    if float(max_two_theta) <= 10.0:
        return _xrd_failure_response(
            params=params,
            code="invalid_angle_range",
            detail="max_two_theta 必须大于 10°",
            canonical=canonical,
            candidates=[],
        )

    all_entries = load_phase_catalog().get("phases", [])
    candidates = [
        entry for entry in all_entries
        if entry.get("formula") == canonical
    ]
    try:
        if source_name == "materials_project":
            structure, provenance = load_materials_project_structure(
                str(material_id or ""),
                formula=canonical,
            )
            selected = {
                "phase": str(material_id),
                "source_id": material_id,
            }
        else:
            selected, candidates = resolve_local_phase(
                canonical,
                phase,
            )
            structure, provenance = load_local_structure(selected)
    except XRDPhaseError as exc:
        return _xrd_failure_response(
            params=params,
            code=exc.code,
            detail=exc.message,
            canonical=canonical,
            candidates=candidates,
        )

    if a is not None:
        if float(a) <= 0:
            return _xrd_failure_response(
                params=params,
                code="invalid_lattice_a",
                detail="a 必须是正数",
                canonical=canonical,
                candidates=candidates,
            )
        old_lattice = structure.lattice
        new_a = float(a)
        new_b = (
            new_a
            if abs(float(old_lattice.a) - float(old_lattice.b)) < 1e-6
            else float(old_lattice.b)
        )
        structure = Structure(
            Lattice.from_parameters(
                new_a,
                new_b,
                float(old_lattice.c),
                float(old_lattice.alpha),
                float(old_lattice.beta),
                float(old_lattice.gamma),
            ),
            structure.species,
            structure.frac_coords,
        )
        provenance["lattice_a_override"] = new_a

    try:
        analyzer = SpacegroupAnalyzer(structure, symprec=0.1)
        space_group = analyzer.get_space_group_symbol()
        space_group_number = analyzer.get_space_group_number()
    except Exception:
        space_group = selected.get("space_group") or "unknown"
        space_group_number = None

    calculator = XRDCalculator(wavelength="CuKa")
    pattern = calculator.get_pattern(
        structure,
        two_theta_range=(10.0, float(max_two_theta)),
        scaled=True,
    )
    peaks = []
    for angle, intensity, d_hkl, reflection_group in zip(
        pattern.x,
        pattern.y,
        pattern.d_hkls,
        pattern.hkls,
    ):
        reflection = reflection_group[0] if reflection_group else {}
        peaks.append({
            "two_theta": round(float(angle), 2),
            "d_spacing_angstrom": round(float(d_hkl), 4),
            "intensity": round(float(intensity), 1),
            "hkl": list(reflection.get("hkl") or []),
            "multiplicity": reflection.get("multiplicity"),
        })
    lattice = structure.lattice
    actual_formula = structure.composition.reduced_formula
    return {
        "tool": "predict_xrd_peaks",
        "status": "ok",
        "params": {
            **params,
            "canonical_formula": actual_formula,
            "phase": selected.get("phase"),
        },
        "result": {
            "canonical_formula": actual_formula,
            "phase": selected.get("phase"),
            "structure_parameters": {
                "atom_count": len(structure),
                "space_group": space_group,
                "space_group_number": space_group_number,
                "lattice": {
                    "a": round(float(lattice.a), 6),
                    "b": round(float(lattice.b), 6),
                    "c": round(float(lattice.c), 6),
                    "alpha": round(float(lattice.alpha), 4),
                    "beta": round(float(lattice.beta), 4),
                    "gamma": round(float(lattice.gamma), 4),
                },
                "volume_A3": round(float(lattice.volume), 4),
                "density_g_cm3": round(float(structure.density), 4),
            },
            "provenance": provenance,
            "wavelength": "Cu Kα (1.5406 Å)",
            "range_2theta_degree": [10.0, float(max_two_theta)],
            "peaks": peaks,
            "n_peaks": len(peaks),
            "method": "ideal kinematic powder diffraction from explicit crystal structure",
        },
        "source": (
            "local_engine:materials_project+pymatgen"
            if source_name == "materials_project"
            else "local_engine:cif_phase_db+pymatgen"
        ),
        "caveat": (
            "理想粉末衍射计算，相对强度按本相最强峰归一化为100；"
            "未包含织构、应变、择优取向、仪器展宽、非晶相或固溶体变化，"
            "不能替代实测图谱或 Rietveld 精修"
            + (
                "；Materials Project 为 DFT 弛豫结构快照，不是实验 CIF"
                if source_name == "materials_project"
                else ""
            )
        ),
    }


def match_xrd_phases(
    observed_peaks: list[float],
    candidate_formula: str | None = None,
    peak_tolerance_deg: float = 0.35,
    min_relative_intensity: float = 5.0,
    max_two_theta: float = 90.0,
    top_k: int = 5,
) -> dict:
    """Match observed 2θ peaks to reviewed local CIF phases (not MP by default)."""
    from agent.xrd_phase_match import match_local_xrd_phases

    params = {
        "observed_peaks": observed_peaks,
        "candidate_formula": candidate_formula,
        "peak_tolerance_deg": peak_tolerance_deg,
        "min_relative_intensity": min_relative_intensity,
        "max_two_theta": max_two_theta,
        "top_k": top_k,
    }
    try:
        result = match_local_xrd_phases(
            observed_peaks,
            candidate_formula=candidate_formula,
            peak_tolerance_deg=peak_tolerance_deg,
            min_relative_intensity=min_relative_intensity,
            max_two_theta=max_two_theta,
            top_k=top_k,
        )
    except Exception as exc:
        return _ok(
            "match_xrd_phases",
            params,
            {"error": f"{type(exc).__name__}: {exc}", "status": "error"},
            "cif_phase_db+pymatgen",
            "本地物相匹配失败；未回退到未声明数据源",
        )
    envelope = _ok(
        "match_xrd_phases",
        params,
        result,
        "cif_phase_db+pymatgen",
        "候选相位仅基于本地已验证 CIF 的理想粉末峰位；必须结合原始谱、元素信息和文献人工复核",
    )
    envelope["status"] = str(result.get("status") or "needs_review")
    envelope["review_required"] = bool(result.get("review_required"))
    return envelope


# ---------- 4. 真实：显微图像颗粒统计（OpenCV）----------
_SCALE_UNIT_TO_UM = {
    "angstrom": 0.0001,
    "nm": 0.001,
    "um": 1.0,
    "mm": 1000.0,
    "cm": 10000.0,
    "m": 1_000_000.0,
}
_SCALE_TEXT_RE = re.compile(
    r"(?<!\d)(\d+(?:\.\d+)?)\s*(ångström|angstrom|nm|µm|μm|um|mm|cm|Å|A|m)\b",
    re.IGNORECASE,
)


def _normalize_length_unit(value: str) -> str | None:
    unit = str(value or "").strip().lower()
    if unit in {"å", "a", "angstrom", "ångström"}:
        return "angstrom"
    if unit in {"µm", "μm", "um"}:
        return "um"
    if unit in _SCALE_UNIT_TO_UM:
        return unit
    return None


def _parse_scale_bar_text(text: str) -> tuple[float, str] | None:
    match = _SCALE_TEXT_RE.search(str(text or ""))
    if not match:
        return None
    value = float(match.group(1))
    unit = _normalize_length_unit(match.group(2))
    if value <= 0 or unit is None:
        return None
    return value, unit


def _scale_bar_ocr_payload(
    *,
    image_path: str | None,
    image_b64: str | None,
) -> dict[str, Any] | None:
    """Reuse the persistent PaddleOCR service when it is available."""
    try:
        config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
        socket_path = str(
            (config.get("matcurvs") or {}).get(
                "paddle_ocr_service_socket"
            )
            or ""
        ).strip()
    except Exception:
        socket_path = ""
    if not socket_path or not Path(socket_path).exists():
        return None
    try:
        if image_path:
            raw = Path(image_path).read_bytes()
        elif image_b64:
            raw = base64.b64decode(image_b64, validate=True)
        else:
            return None
    except Exception:
        return None
    payload = {
        "request_id": "analyze_image_scale_bar",
        "task": "ocr",
        "image_b64": base64.b64encode(raw).decode("ascii"),
    }
    try:
        with service_slot("ocr", timeout_seconds=12.0, request_id="scale_bar_ocr"):
            client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            client.settimeout(12.0)
            try:
                client.connect(socket_path)
                client.sendall(
                    json.dumps(payload, ensure_ascii=False).encode("utf-8") + b"\n"
                )
                with client.makefile("rb") as reader:
                    line = reader.readline(4 * 1024 * 1024 + 1)
            finally:
                client.close()
    except Exception:
        return None
    if not line or len(line) > 4 * 1024 * 1024:
        return None
    try:
        response = json.loads(line.decode("utf-8"))
    except Exception:
        return None
    if not response.get("ok"):
        return None
    ocr = response.get("ocr")
    return ocr if isinstance(ocr, dict) else None


def _detect_horizontal_scale_bar_pixels(
    gray,
    bbox: list[list[float]] | None,
) -> float | None:
    """Find a solid high-contrast horizontal bar near an OCR scale label."""
    import cv2
    import numpy as np

    if gray is None or getattr(gray, "size", 0) == 0:
        return None
    height, width = gray.shape[:2]
    if bbox and len(bbox) >= 4:
        points = np.asarray(bbox, dtype=float)
        x0 = max(0, int(points[:, 0].min()))
        x1 = min(width - 1, int(points[:, 0].max()))
        y0 = max(0, int(points[:, 1].min()))
        y1 = min(height - 1, int(points[:, 1].max()))
    else:
        x0, x1 = 0, width - 1
        y0, y1 = int(height * 0.72), height - 1
    text_height = max(6, y1 - y0 + 1)
    text_width = max(12, x1 - x0 + 1)
    search_x0 = max(0, x0 - max(60, int(width * 0.28)))
    search_x1 = min(width, x1 + max(60, int(width * 0.28)))
    search_y0 = max(0, y0 - max(24, int(height * 0.12)))
    search_y1 = min(height, y1 + max(24, int(height * 0.12)))
    roi = gray[search_y0:search_y1, search_x0:search_x1]
    if roi.size == 0:
        return None
    background = float(np.median(roi))
    bright_bar = background < 128.0
    low, high = np.percentile(roi, [10, 90])
    contrast = max(24.0, float(high - low) * 0.55)
    if bright_bar:
        mask = (roi > background + contrast).astype(np.uint8) * 255
    else:
        mask = (roi < background - contrast).astype(np.uint8) * 255
    # Remove text characters and keep long, thin horizontal runs. A 1-pixel
    # line survives a horizontal opening; letters do not form one long run.
    open_width = max(5, min(19, int(width / 80)))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (open_width, 1))
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    count, _, stats, _ = cv2.connectedComponentsWithStats(opened, 8)
    if count <= 1:
        return None
    candidates = []
    for index in range(1, count):
        x = int(stats[index, cv2.CC_STAT_LEFT])
        y = int(stats[index, cv2.CC_STAT_TOP])
        w = int(stats[index, cv2.CC_STAT_WIDTH])
        h = int(stats[index, cv2.CC_STAT_HEIGHT])
        area = int(stats[index, cv2.CC_STAT_AREA])
        if w < max(12, int(width * 0.02)) or w > max(24, int(width * 0.48)):
            continue
        if h > max(8, int(height * 0.035)) or w / max(1, h) < 4.0:
            continue
        if area / max(1, w * h) < 0.35:
            continue
        absolute_x0 = search_x0 + x
        absolute_x1 = absolute_x0 + w
        absolute_y = search_y0 + y + h / 2.0
        vertical_gap = abs(absolute_y - (y0 + y1) / 2.0)
        if vertical_gap > max(height * 0.16, text_height * 3.0):
            continue
        horizontal_gap = max(0.0, max(x0 - absolute_x1, absolute_x0 - x1))
        if horizontal_gap > max(width * 0.25, text_width * 2.0):
            continue
        score = vertical_gap + horizontal_gap * 0.35 - min(w, width * 0.18) * 0.02
        candidates.append((score, float(w)))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return round(candidates[0][1], 2)


def _detect_micrograph_scale_bar(
    gray,
    *,
    image_path: str | None,
    image_b64: str | None,
    explicit_value: float | None = None,
    explicit_unit: str | None = None,
    explicit_pixels: float | None = None,
) -> dict[str, Any]:
    """Return an always-complete scale-bar contract for micrographs."""
    import numpy as np

    contract: dict[str, Any] = {
        "scale_bar_present": False,
        "scale_bar_text": None,
        "scale_bar_pixels": None,
        "scale_bar_value": None,
        "scale_bar_unit": None,
        "pixels_per_unit": None,
        "pixels_per_um": None,
        "physical_size_available": False,
        "calibration_status": "uncalibrated",
        "scale_bar_method": "none",
    }
    if (
        explicit_value is not None
        and explicit_value > 0
        and explicit_pixels is not None
        and explicit_pixels > 0
    ):
        unit = _normalize_length_unit(str(explicit_unit or ""))
        if unit is not None:
            pixels_per_unit = float(explicit_pixels) / float(explicit_value)
            pixels_per_um = pixels_per_unit / _SCALE_UNIT_TO_UM[unit]
            contract.update({
                "scale_bar_present": True,
                "scale_bar_text": f"{explicit_value:g} {unit}",
                "scale_bar_pixels": round(float(explicit_pixels), 2),
                "scale_bar_value": float(explicit_value),
                "scale_bar_unit": unit,
                "pixels_per_unit": round(pixels_per_unit, 6),
                "pixels_per_um": round(pixels_per_um, 6),
                "physical_size_available": True,
                "calibration_status": "calibrated",
                "scale_bar_method": "explicit_user_calibration",
            })
            return contract

    ocr = _scale_bar_ocr_payload(
        image_path=image_path,
        image_b64=image_b64,
    )
    if not ocr:
        return contract
    texts = list(ocr.get("texts") or [])
    boxes = list(ocr.get("boxes") or [])
    scores = list(ocr.get("scores") or [])
    height = gray.shape[0] if gray is not None else 1
    candidates = []
    for index, text in enumerate(texts):
        parsed = _parse_scale_bar_text(str(text))
        if parsed is None:
            continue
        box = boxes[index] if index < len(boxes) else None
        score = float(scores[index]) if index < len(scores) else 0.0
        if score < 0.45:
            continue
        if box and len(box) >= 4:
            points = np.asarray(box, dtype=float)
            center_y = float(points[:, 1].mean())
            # Micrograph scale bars are usually in the lower or upper corners,
            # never in the central plotting region of a line chart.
            if 0.22 * height < center_y < 0.78 * height:
                continue
        pixel_length = _detect_horizontal_scale_bar_pixels(gray, box)
        if pixel_length is None:
            continue
        candidates.append((score, str(text), parsed[0], parsed[1], pixel_length))
    if not candidates:
        return contract
    candidates.sort(key=lambda item: item[0], reverse=True)
    _, text, value, unit, pixel_length = candidates[0]
    pixels_per_unit = float(pixel_length) / value
    pixels_per_um = pixels_per_unit / _SCALE_UNIT_TO_UM[unit]
    contract.update({
        "scale_bar_present": True,
        "scale_bar_text": text,
        "scale_bar_pixels": round(float(pixel_length), 2),
        "scale_bar_value": value,
        "scale_bar_unit": unit,
        "pixels_per_unit": round(pixels_per_unit, 6),
        "pixels_per_um": round(pixels_per_um, 6),
        "physical_size_available": True,
        "calibration_status": "calibrated",
        "scale_bar_method": "persistent_ocr_plus_horizontal_bar",
    })
    return contract


def _particle_size_summary(values: list[float]) -> dict[str, float | None]:
    import numpy as np

    if not values:
        return {"d10": None, "d50": None, "d90": None, "mean": None}
    array = np.asarray(values, dtype=float)
    return {
        "d10": round(float(np.percentile(array, 10)), 3),
        "d50": round(float(np.percentile(array, 50)), 3),
        "d90": round(float(np.percentile(array, 90)), 3),
        "mean": round(float(array.mean()), 3),
    }


def _attach_sem_contract(envelope: dict, *, source_file: str | None) -> dict:
    from agent.materials_metrics import build_sem_contract

    data = envelope.get("result")
    if not isinstance(data, dict) or "scale_bar_present" not in data:
        return envelope
    contract = build_sem_contract(
        result=data,
        source_file=source_file,
        caveat=str(envelope.get("caveat") or ""),
    )
    data["analysis_contract"] = contract
    data["research_readiness"] = contract.get("research_readiness")
    data["status"] = contract["status"]
    data["review_required"] = contract["review_required"]
    envelope["status"] = contract["status"]
    envelope["review_required"] = contract["review_required"]
    return envelope


def analyze_image(
    image_b64: str | None = None,
    image_path: str | None = None,
    mode: str = "grain",
    scale_bar_value: float | None = None,
    scale_bar_unit: str | None = None,
    scale_bar_pixels: float | None = None,
    fiber_polarity: str = "auto",
) -> dict:
    """用 OpenCV 分析显微图像：颗粒计数 / 晶粒边界检测。

    输入二选一：base64 图片 或 本地路径。比例尺只有在 OCR 文本与实际水平条
    像素长度都可靠时才参与物理尺寸换算；否则保留完整字段并显式标记未标定。
    """
    import cv2
    import numpy as np

    if image_path:
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return _ok(
                "analyze_image",
                {"image_path": image_path},
                {"error": "cannot read image"},
                "opencv",
            )
    elif image_b64:
        raw = base64.b64decode(image_b64)
        arr = np.frombuffer(raw, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return _ok(
                "analyze_image",
                {},
                {"error": "cannot decode base64"},
                "opencv",
            )
    else:
        return _ok(
            "analyze_image",
            {},
            {"error": "need image_path or image_b64"},
            "opencv",
        )

    h, w = img.shape
    mode = str(mode or "grain").strip().lower()
    if mode not in {"grain", "particles", "fibers"}:
        return _ok(
            "analyze_image",
            {"mode": mode, "size": [w, h]},
            {
                "error": "mode must be grain, particles or fibers",
                "supported": ["grain", "particles", "fibers"],
            },
            "opencv",
        )
    scale = _detect_micrograph_scale_bar(
        img,
        image_path=image_path,
        image_b64=image_b64,
        explicit_value=scale_bar_value,
        explicit_unit=scale_bar_unit,
        explicit_pixels=scale_bar_pixels,
    )
    pixels_per_um = scale.get("pixels_per_um")
    calibrated = bool(scale.get("physical_size_available")) and pixels_per_um
    physical_metrics: dict[str, Any] | None = None
    if mode == "fibers":
        from agent.micrograph_fibers import analyze_fibers

        fiber_result = analyze_fibers(
            img,
            pixels_per_um=float(pixels_per_um) if calibrated else None,
            polarity=fiber_polarity,
        )
        physical_metrics = fiber_result.get("physical_metrics")
        result = {
            **scale,
            **fiber_result,
            "mode": mode,
            "physical_metrics": physical_metrics,
            "image_size_px": [w, h],
        }
        caveat = (
            "已使用检测到的比例尺；纤维长度/宽度是二维投影统计，交叉和边界截断仍需复核"
            if calibrated
            else "未检测到可靠比例尺；当前只输出像素域纤维长度/取向统计，不能报告真实 μm"
        )
        envelope = _ok(
            "analyze_image",
            {
                "mode": mode,
                "size": [w, h],
                "scale_bar_value": scale_bar_value,
                "scale_bar_unit": scale_bar_unit,
                "scale_bar_pixels": scale_bar_pixels,
                "fiber_polarity": fiber_polarity,
            },
            result,
            "opencv+skimage",
            caveat,
        )
        return _attach_sem_contract(envelope, source_file=image_path)
    # Otsu 阈值分割（无需手动调参，对显微图鲁棒）
    _, bw = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if mode == "particles":
        n, labels, stats, centroids = cv2.connectedComponentsWithStats(bw)
        components = [
            row for row in stats[1:] if int(row[cv2.CC_STAT_AREA]) > 10
        ]
        areas = sorted(
            [int(row[cv2.CC_STAT_AREA]) for row in components],
            reverse=True,
        )
        equivalent_diameters = [
            2.0 * float(np.sqrt(float(area) / np.pi))
            for area in areas
        ]
        size_px = _particle_size_summary(equivalent_diameters)
        mean_particle_size_um = None
        if calibrated and size_px["mean"] is not None:
            mean_particle_size_um = round(
                float(size_px["mean"]) / float(pixels_per_um),
                4,
            )
            physical_metrics = {
                "mean_equivalent_diameter_um": mean_particle_size_um,
                "d10_um": round(float(size_px["d10"]) / float(pixels_per_um), 4),
                "d50_um": round(float(size_px["d50"]) / float(pixels_per_um), 4),
                "d90_um": round(float(size_px["d90"]) / float(pixels_per_um), 4),
            }
        result = {
            **scale,
            "mode": mode,
            "particle_count": len(areas),
            "area_px_top10": areas[:10],
            "mean_area_px": round(float(np.mean(areas)), 1) if areas else 0,
            "particle_equivalent_diameter_px": size_px,
            "mean_particle_size_um": mean_particle_size_um,
            "physical_metrics": physical_metrics,
            "image_size_px": [w, h],
        }
        caveat = (
            "已使用检测到的比例尺完成像素-长度换算；颗粒分割与等效圆直径仍受图像阈值影响"
            if calibrated
            else "未检测到可靠比例尺；当前仅输出像素域统计，不能报告真实 μm 尺寸"
        )
        envelope = _ok(
            "analyze_image",
            {
                "mode": mode,
                "size": [w, h],
                "scale_bar_value": scale_bar_value,
                "scale_bar_unit": scale_bar_unit,
                "scale_bar_pixels": scale_bar_pixels,
            },
            result,
            "opencv",
            caveat,
        )
        return _attach_sem_contract(envelope, source_file=image_path)
    # grain 模式：Canny 边缘 + 轮廓
    edges = cv2.Canny(img, 50, 150)
    contours, _ = cv2.findContours(
        edges,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    valid_contours = []
    perimeters = []
    equivalent_diameters = []
    for contour in contours:
        perimeter = float(cv2.arcLength(contour, True))
        if perimeter <= 20:
            continue
        valid_contours.append(contour)
        perimeters.append(perimeter)
        area = float(cv2.contourArea(contour))
        if area > 0:
            equivalent_diameters.append(2.0 * float(np.sqrt(area / np.pi)))
    mean_perimeter_px = (
        round(float(np.mean(perimeters)), 1) if perimeters else 0.0
    )
    size_px = _particle_size_summary(equivalent_diameters)
    mean_perimeter_um = None
    mean_grain_size_um = None
    if calibrated and perimeters:
        mean_perimeter_um = round(
            mean_perimeter_px / float(pixels_per_um),
            4,
        )
        if size_px["mean"] is not None:
            mean_grain_size_um = round(
                float(size_px["mean"]) / float(pixels_per_um),
                4,
            )
        physical_metrics = {
            "mean_perimeter_um": mean_perimeter_um,
            "mean_equivalent_diameter_um": mean_grain_size_um,
            "d10_um": round(float(size_px["d10"]) / float(pixels_per_um), 4),
            "d50_um": round(float(size_px["d50"]) / float(pixels_per_um), 4),
            "d90_um": round(float(size_px["d90"]) / float(pixels_per_um), 4),
        }
    result = {
        **scale,
        "mode": mode,
        "edge_contours": len(valid_contours),
        "mean_perimeter_px": mean_perimeter_px,
        "contour_equivalent_diameter_px": size_px,
        "mean_perimeter_um": mean_perimeter_um,
        "mean_particle_size_um": mean_grain_size_um,
        "physical_metrics": physical_metrics,
        "image_size_px": [w, h],
    }
    caveat = (
        "已使用检测到的比例尺完成像素-长度换算；边缘分割仍是定性估计"
        if calibrated
        else "未检测到可靠比例尺；当前仅输出像素域统计，不能报告真实 μm 尺寸"
    )
    envelope = _ok(
        "analyze_image",
        {
            "mode": mode,
            "size": [w, h],
            "scale_bar_value": scale_bar_value,
            "scale_bar_unit": scale_bar_unit,
            "scale_bar_pixels": scale_bar_pixels,
        },
        result,
        "opencv",
        caveat,
    )
    return _attach_sem_contract(envelope, source_file=image_path)


def _load_image(image_path: str | None, image_b64: str | None = None):
    """统一加载图片为灰度 numpy 数组，供图片工具复用。"""
    import cv2
    import numpy as np

    if image_path:
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        return img
    if image_b64:
        arr = np.frombuffer(base64.b64decode(image_b64), dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    return None


# ---------- 5. 真实：图片类型识别（决定工具路由）----------
def _image_family(image_class: str | None) -> str:
    if image_class in {"line_chart", "xrd_or_spectrum", "spectrum", "chart"}:
        return "chart"
    if image_class == "micrograph":
        return "micrograph"
    return "unknown"


def _second_opinion_image_class(
    *,
    foreground_ratio: float,
    col_cv: float,
    row_cv: float,
    has_frame: bool,
    horizontal_rules: int,
    vertical_rules: int,
) -> str:
    """Independent deterministic cross-check for the primary OpenCV rule.

    This is intentionally called a second opinion, not a trained classifier.
    It emphasizes texture uniformity and foreground coverage, which is where
    microscope images and dense scientific plots most often diverge.
    """
    texture_cv = max(float(col_cv), float(row_cv))
    if foreground_ratio >= 0.52 and texture_cv < 0.85:
        return "micrograph"
    if has_frame and foreground_ratio < 0.48:
        return "line_chart"
    if foreground_ratio < 0.32 and texture_cv >= 1.0:
        return "spectrum"
    if foreground_ratio >= 0.40 and texture_cv < 0.60:
        return "micrograph"
    if has_frame or horizontal_rules + vertical_rules >= 3:
        return "line_chart"
    return "micrograph"


def detect_image_type(image_path: str | None = None, image_b64: str | None = None) -> dict:
    """识别材料图片类型：line_chart / spectrum / micrograph。

    启发式规则（无需 ML 模型，确定性）：
      - 谱图：存在明显单值曲线特征——每列(x)非背景像素集中在少数 y，且背景占比高
      - 显微图：纹理/区域分布，前景像素在 x 方向分布均匀
    """
    import numpy as np

    import cv2

    img = _load_image(image_path, image_b64)
    if img is None:
        return _ok("detect_image_type", {}, {"error": "cannot read image"}, "opencv")
    h, w = img.shape
    # 二值化后统计每列前景像素数的方差：谱图列方差大（线状），显微图列方差小（面状）
    _, bw = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    col_counts = (bw > 0).sum(axis=0).astype(float)
    row_counts = (bw > 0).sum(axis=1).astype(float)
    col_cv = col_counts.std() / (col_counts.mean() + 1e-6)   # 列变异系数
    row_cv = row_counts.std() / (row_counts.mean() + 1e-6)
    fg_ratio = (bw > 0).mean()
    edges = cv2.Canny(img, 50, 150)
    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        threshold=max(25, min(h, w) // 6),
        minLineLength=int(min(h, w) * 0.25),
        maxLineGap=max(5, int(min(h, w) * 0.04)),
    )
    horizontal = vertical = 0
    if lines is not None:
        for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
            if abs(y2 - y1) <= max(2, abs(x2 - x1) * 0.03):
                horizontal += 1
            elif abs(x2 - x1) <= max(2, abs(y2 - y1) * 0.03):
                vertical += 1
    has_frame = horizontal >= 1 and vertical >= 1

    # 科学折线图通常有清晰的坐标框，应优先进入 MatCurvs，
    # 不能因为全图看起来像“面状纹理”就交给显微图统计。
    if has_frame and fg_ratio < 0.50:
        kind = "line_chart"
        hint = "检测到坐标框和折线结构；优先使用 MatCurvs 曲线提取"
    # 无封闭坐标框但符合稀疏单值曲线特征时，仍标为谱图。
    elif fg_ratio < 0.35 and (col_cv > 1.2 or row_cv > 1.2):
        kind = "xrd_or_spectrum"
        hint = "疑似衍射谱/光谱（线状曲线）；可用 analyze_xrd_image 提取峰位"
    else:
        kind = "micrograph"
        hint = "疑似显微图像（面状纹理）；可用 analyze_image 做晶粒/颗粒统计"
    second_opinion = _second_opinion_image_class(
        foreground_ratio=float(fg_ratio),
        col_cv=float(col_cv),
        row_cv=float(row_cv),
        has_frame=has_frame,
        horizontal_rules=horizontal,
        vertical_rules=vertical,
    )
    primary_family = _image_family(kind)
    second_family = _image_family(second_opinion)
    conflict = (
        primary_family != second_family
        and "unknown" not in {primary_family, second_family}
    )
    recommended_route = (
        second_family if conflict else primary_family
    )
    if recommended_route == "micrograph":
        recommended_tool = "analyze_image"
        if conflict:
            hint = "规则冲突：第二意见支持显微图，建议先复核并按显微图统计"
    else:
        recommended_tool = (
            "analyze_xrd_image"
            if kind == "xrd_or_spectrum" and not conflict
            else "extract_curves"
        )
        if conflict:
            hint = "规则冲突：第二意见支持曲线/谱图，建议先复核并按曲线提取"
    return _ok(
        "detect_image_type", {"size": [w, h]},
        {
            "type": kind,
            "primary_class": kind,
            "second_opinion_class": second_opinion,
            "classification_conflict": conflict,
            "recommended_route": recommended_route,
            "recommended_tool": recommended_tool,
            "review_required": conflict,
            "foreground_ratio": round(float(fg_ratio), 3),
            "col_cv": round(float(col_cv), 2),
            "row_cv": round(float(row_cv), 2),
            "has_frame": has_frame,
            "horizontal_rules": horizontal,
            "vertical_rules": vertical,
            "evidence": {
                "foreground_ratio": round(float(fg_ratio), 3),
                "col_cv": round(float(col_cv), 2),
                "row_cv": round(float(row_cv), 2),
                "axis_evidence": bool(has_frame),
                "horizontal_rules": horizontal,
                "vertical_rules": vertical,
            },
            "hint": hint,
        },
        "opencv",
        "启发式规则判定，复杂图片建议人工确认类型",
    )


# ---------- 6. 真实：XRD 谱图峰位提取（OpenCV）----------
def analyze_xrd_image(image_path: str | None = None, image_b64: str | None = None,
                      top_n: int = 8) -> dict:
    """从 XRD 谱图图片中提取衍射峰的大致横轴位置（像素坐标）。

    注意：不做 2θ 标定（需知道坐标轴刻度），返回相对像素位置供参考。
    """
    import cv2
    import numpy as np

    img = _load_image(image_path, image_b64)
    if img is None:
        return _ok("analyze_xrd_image", {}, {"error": "cannot read image"}, "opencv")
    h, w = img.shape
    # 谱线为深色曲线：每列取最暗像素的 y 坐标 = 该 x 处曲线高度（y 越小强度越高）
    darkest_y = img.argmin(axis=0).astype(float)
    # 只保留确实有深色线的列（最暗像素显著低于背景），否则记为基线
    darkest_val = img.min(axis=0)
    valid = darkest_val < 200
    baseline = np.median(darkest_y[valid]) if valid.any() else h
    intensity = np.where(valid, baseline - darkest_y, 0.0)  # 相对强度：峰顶高于基线越多越强
    # 平滑
    k = max(3, w // 150)
    intensity = np.convolve(intensity, np.ones(k) / k, mode="same")
    # 局部极大值检测（峰顶）
    peak_thresh = intensity.max() * 0.25
    peaks = []
    for x in range(k, w - k):
        if intensity[x] >= intensity[x-1] and intensity[x] > intensity[x+1] and intensity[x] > peak_thresh:
            peaks.append((x, float(intensity[x])))
    # 非极大抑制：20px 内只保留最强峰
    peaks.sort(key=lambda t: t[1], reverse=True)
    suppressed = []
    for x, v in peaks:
        if all(abs(x - px) > 20 for px, _ in suppressed):
            suppressed.append((x, v))
        if len(suppressed) >= top_n:
            break
    suppressed.sort(key=lambda t: t[0])  # 按横轴排序
    return _ok(
        "analyze_xrd_image", {"size": [w, h], "top_n": top_n},
        {
            "peak_x_px": [int(x) for x, _ in suppressed],
            "peak_relative_intensity": [round(float(v / (intensity.max() + 1e-6)), 2) for _, v in suppressed],
            "n_peaks": len(suppressed),
        },
        "opencv",
        "横轴为像素坐标；需根据图片坐标轴手动标定为 2θ 角度才能做物相检索",
    )


# ---------- 7. 接口封装：DFT/VASP（不真算）----------
def dft_interface(formula: str, task: str = "bandgap", functional: str = "PBE") -> dict:
    """生成 VASP/DFT 计算任务描述（接口封装，本机不执行）。

    真实 DFT 需要：Linux 集群 + VASP 商业授权（或 Quantum ESPRESSO 开源版）。
    本工具只产出可提交的任务参数模板，供面试讲 tool contract 设计。
    """
    return _ok(
        "dft_interface", {"formula": formula, "task": task, "functional": functional},
        {
            "status": "interface_only",
            "suggested_engine": "VASP (licensed) or Quantum ESPRESSO (open-source)",
            "task_template": {
                "system": formula,
                "functional": functional,
                "calculation": task,
                "encut_eV": 400,
                "kpoints": [4, 4, 4],
                "requires": "HPC cluster + pseudopotentials",
            },
            "local_alternative": "pymatgen 可生成 POSCAR/POTCAR 输入文件；实际计算需外部引擎",
        },
        "interface",
        "⚠️ 本机不执行 DFT 计算（8GB 内存 + 无授权）；此工具仅生成任务描述，不返回真实能带/带隙值",
    )


# ---------- 6. 接口封装：XMD / 分子动力学 ----------
def md_interface(formula: str, ensemble: str = "NVT", temperature_k: int = 300) -> dict:
    """生成 XMD/ASE-MD 参数模板（接口封装）。

    XMD 是老式 MD 程序； ASE 有内置分子动力学可真跑小体系，
    但长时间/大体系仍需集群。此处返回任务描述。
    """
    return _ok(
        "md_interface", {"formula": formula, "ensemble": ensemble, "T_K": temperature_k},
        {
            "status": "interface_only",
            "legacy_engine": "XMD (deprecated)",
            "recommended_engine": "ASE MolecularDynamics",
            "template": {
                "ensemble": ensemble,
                "temperature_K": temperature_k,
                "timestep_fs": 1.0,
                "steps": 1000,
                "potential": "EMT (ASE built-in, fast) or external",
            },
            "hint": " ASE 的 EMT 势函数可对 Cu/Ag/Au/Ni/Pd/Pt 做快速 MD 演示",
        },
        "interface",
        "⚠️ 本工具返回参数模板，不执行长时间 MD；小体系可改用 ase.md 真实跑",
    )


def _load_curve_series(
    curve_file: str,
    series_index: int = 0,
    series_label: str | None = None,
) -> dict[str, Any]:
    path = Path(curve_file)
    if not path.is_file():
        raise FileNotFoundError(curve_file)
    if path.suffix.lower() == ".csv":
        groups: dict[str, list[list[float]]] = {}
        detected_spaces: set[str] = set()
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            fields = list(reader.fieldnames or [])
            if {"x", "y"}.issubset(fields):
                x_column, y_column = "x", "y"
            else:
                coordinates = [
                    field for field in fields
                    if field not in {"series", "panel", "y_low", "y_high"}
                ]
                if len(coordinates) < 2:
                    raise ValueError("CSV curve file has no coordinate columns")
                x_column, y_column = coordinates[:2]
            for row in reader:
                try:
                    space = str(row.get("coordinate_space") or "")
                    if space in {"normalized_manual", "normalized_pixel"}:
                        x_raw = row.get("normalized_x")
                        y_raw = row.get("normalized_y")
                    elif space == "x_real_y_pixel":
                        x_raw = row.get("x")
                        y_raw = row.get("pixel_y")
                    elif space == "real":
                        x_raw = row.get("x")
                        y_raw = row.get("y")
                    elif "pixel_x" in fields:
                        x_raw = row.get("pixel_x")
                        y_raw = row.get("pixel_y")
                    else:
                        x_raw = row.get(x_column)
                        y_raw = row.get(y_column)
                    x = float(x_raw)
                    y = float(y_raw)
                except (KeyError, TypeError, ValueError):
                    continue
                if row.get("coordinate_space"):
                    detected_spaces.add(str(row["coordinate_space"]))
                label = str(row.get("series") or row.get("panel") or "series_1")
                groups.setdefault(label, []).append([x, y])
        if not groups:
            raise ValueError("CSV curve file contains no finite points")
        if series_label is not None and str(series_label) not in groups:
            if len(groups) == 1:
                series_label = next(iter(groups))
            else:
                raise ValueError(f"curve label not found: {series_label}")
        label = (
            str(series_label)
            if series_label is not None
            else list(groups)[
                min(max(0, int(series_index)), len(groups) - 1)
            ]
        )
        return {
            "label": label,
            "points": groups[label],
            "coordinate_space": (
                next(iter(detected_spaces))
                if len(detected_spaces) == 1
                else "real"
            ),
            "source_file": str(path),
        }

    payload = json.loads(path.read_text(encoding="utf-8"))
    lines = payload.get("lines")
    if isinstance(lines, (dict, list)) and lines:
        line_items = list(lines.items()) if isinstance(lines, dict) else lines
        normalized_lines = []
        for item in line_items:
            if isinstance(item, tuple) and len(item) == 2:
                label, line = item
            elif isinstance(item, dict):
                label = item.get("label") or item.get("name")
                line = item
            else:
                continue
            points = line.get("points") if isinstance(line, dict) else None
            normalized = []
            for point in points or []:
                if not isinstance(point, dict):
                    continue
                real = point.get("real")
                if isinstance(real, (list, tuple)) and len(real) >= 2:
                    normalized.append([float(real[0]), float(real[1])])
            if len(normalized) >= 3:
                normalized_lines.append((str(label), normalized))
        if normalized_lines:
            if series_label is not None:
                selected = next(
                    (
                        item for item in normalized_lines
                        if item[0] == str(series_label)
                    ),
                    None,
                )
                if selected is None:
                    if len(normalized_lines) == 1:
                        selected = normalized_lines[0]
                    else:
                        raise ValueError(
                            f"curve label not found: {series_label}"
                        )
            else:
                selected = normalized_lines[
                    min(max(0, int(series_index)), len(normalized_lines) - 1)
                ]
            return {
                "label": selected[0],
                "points": selected[1],
                "coordinate_space": "real",
                "source_file": str(path),
            }

    curves = payload.get("curves")
    if not isinstance(curves, list):
        curves = payload.get("extraction", {}).get("result", {}).get("curves")
    if not isinstance(curves, list):
        curves = payload.get("result", {}).get("curves")
    if not isinstance(curves, list) or not curves:
        raise ValueError("JSON curve file contains no curves")
    if series_label is not None:
        curve = next(
            (
                item for item in curves
                if isinstance(item, dict)
                and str(item.get("label")) == str(series_label)
            ),
            None,
        )
        if curve is None:
            if len(curves) == 1:
                curve = curves[0]
            else:
                raise ValueError(f"curve label not found: {series_label}")
    else:
        curve = curves[min(max(0, int(series_index)), len(curves) - 1)]
    real = curve.get("real_points") if isinstance(curve, dict) else None
    coupled = (
        curve.get("x_real_y_pixel_points")
        if isinstance(curve, dict)
        else None
    )
    pixel = curve.get("pixel_points") if isinstance(curve, dict) else None
    generic = curve.get("points") if isinstance(curve, dict) else curve
    coordinate_space = (
        str(curve.get("coordinate_space"))
        if isinstance(curve, dict) and curve.get("coordinate_space")
        else "real"
        if real
        else "pixel"
    )
    if coordinate_space == "x_real_y_pixel":
        points = coupled or real or generic or pixel or []
    elif coordinate_space in {
        "real",
        "normalized_manual",
        "normalized_pixel",
    }:
        points = real or generic or coupled or pixel or []
    else:
        points = pixel or generic or real or []
    normalized = []
    for point in points:
        if isinstance(point, dict):
            x = point.get("x", point.get("real_x", point.get("pixel_x")))
            y = point.get("y", point.get("real_y", point.get("pixel_y")))
        elif isinstance(point, (list, tuple)) and len(point) >= 2:
            x, y = point[0], point[1]
        else:
            continue
        try:
            normalized.append([float(x), float(y)])
        except (TypeError, ValueError):
            continue
    if len(normalized) < 3:
        raise ValueError("selected curve has fewer than three usable points")
    return {
        "label": curve.get("label") if isinstance(curve, dict) else None,
        "points": normalized,
        "coordinate_space": coordinate_space,
        "source_file": str(path),
    }


def _fit_peak_curve(
    xs,
    ys,
    center: float,
    model: str = "pseudo_voigt",
) -> dict:
    """Fit one local peak with a constant baseline."""
    import numpy as np
    from scipy.optimize import curve_fit

    x_span = max(1e-12, float(np.ptp(xs)))
    radius = max(x_span * 0.08, 0.25)
    mask = np.abs(xs - float(center)) <= radius
    local_x = np.asarray(xs[mask], dtype=float)
    local_y = np.asarray(ys[mask], dtype=float)
    if len(local_x) < 7:
        raise ValueError("insufficient points around peak")
    x0 = float(local_x[np.argmax(local_y)])
    baseline0 = float(np.percentile(local_y, 10))
    amplitude0 = max(1e-9, float(local_y.max()) - baseline0)
    width0 = max(radius / 6.0, 1e-9)

    if model == "gaussian":
        def profile(x, amplitude, position, sigma, baseline):
            return baseline + amplitude * np.exp(
                -0.5 * ((x - position) / sigma) ** 2
            )
        p0 = [amplitude0, x0, width0, baseline0]
        lower = [0.0, float(local_x.min()), 1e-9, -np.inf]
        upper = [np.inf, float(local_x.max()), radius, np.inf]
    elif model == "lorentzian":
        def profile(x, amplitude, position, gamma, baseline):
            return baseline + amplitude / (
                1.0 + ((x - position) / gamma) ** 2
            )
        p0 = [amplitude0, x0, width0, baseline0]
        lower = [0.0, float(local_x.min()), 1e-9, -np.inf]
        upper = [np.inf, float(local_x.max()), radius, np.inf]
    elif model == "pseudo_voigt":
        def profile(x, amplitude, position, width, eta, baseline):
            gaussian = np.exp(-0.5 * ((x - position) / width) ** 2)
            lorentzian = 1.0 / (1.0 + ((x - position) / width) ** 2)
            return baseline + amplitude * (
                eta * lorentzian + (1.0 - eta) * gaussian
            )
        p0 = [amplitude0, x0, width0, 0.5, baseline0]
        lower = [0.0, float(local_x.min()), 1e-9, 0.0, -np.inf]
        upper = [np.inf, float(local_x.max()), radius, 1.0, np.inf]
    else:
        raise ValueError("peak_model must be gaussian, lorentzian or pseudo_voigt")

    parameters, _ = curve_fit(
        profile,
        local_x,
        local_y,
        p0=p0,
        bounds=(lower, upper),
        maxfev=20000,
    )
    fitted = profile(local_x, *parameters)
    residual = local_y - fitted
    total = float(np.sum((local_y - local_y.mean()) ** 2))
    r2 = 1.0 - float(np.sum(residual ** 2)) / max(1e-12, total)
    amplitude = float(parameters[0])
    position = float(parameters[1])
    width = float(parameters[2])
    if model == "gaussian":
        fwhm = 2.354820045 * width
        eta = 0.0
        baseline = float(parameters[3])
    elif model == "lorentzian":
        fwhm = 2.0 * width
        eta = 1.0
        baseline = float(parameters[3])
    else:
        eta = float(parameters[3])
        fwhm = (
            eta * 2.0 * width
            + (1.0 - eta) * 2.354820045 * width
        )
        baseline = float(parameters[4])
    area = float(np.trapezoid(fitted - baseline, local_x))
    return {
        "model": model,
        "center": round(position, 6),
        "amplitude": round(amplitude, 6),
        "fwhm": round(fwhm, 6),
        "area": round(area, 6),
        "eta_lorentzian": round(eta, 6),
        "baseline": round(baseline, 6),
        "r2": round(r2, 6),
        "points_used": int(len(local_x)),
        "fit_range": [float(local_x.min()), float(local_x.max())],
    }


def _analyze_curve_file_impl(
    curve_file: str,
    task: str = "peaks",
    series_index: int = 0,
    curve_label: str | None = None,
    secondary_series_index: int = 1,
    secondary_curve_label: str | None = None,
    x_query: float | None = None,
    range_a: float | None = None,
    range_b: float | None = None,
    x_center: float | None = None,
    fwhm_deg: float | None = None,
    prominence_fraction: float = 0.08,
    x_ranges: list[list[float]] | None = None,
    peak_model: str = "pseudo_voigt",
    max_peaks: int = 10,
    top_n: int = 3,
    d_range: list[float] | None = None,
    g_range: list[float] | None = None,
    analysis_type: str | None = None,
    wavelength_A: float | None = None,
    shape_factor_k: float | None = None,
    instrument_fwhm_deg: float | None = None,
    ratio_mode: str = "height",
    baseline_method: str = "none",
    baseline_parameter: float | None = None,
    current_a: float | None = None,
    sample_mass_g: float | None = None,
    time_unit: str | None = None,
    voltage_unit: str | None = None,
    voltage_range: list[float] | None = None,
    frequency_hz: list[float] | None = None,
    branch: str = "full",
) -> dict:
    # ##20261212 qing.zhou [HARD-PATH]
    # 先识别 CSV/JSON/L1 schema，再按 coordinate_space 选择 x/y 列。pixel 或
    # normalized 数据不能静默当作 real；峰位、FWHM 和面积必须携带 caveat。
    """Analyze a calibrated CSV or MatCurvs/Plottracer JSON curve.

    Supported tasks include summary, y_at_x, argmax_in_range, y_amplitude,
    peaks, fit_peaks, fwhm_main_peak, peak_ratio, Raman peak/ratio, stacked
    offset, Scherrer size and EIS intercept. Material-specific calculations
    refuse pixel-only coordinates unless the task does not need units.
    """

    import numpy as np
    from scipy.signal import find_peaks

    params = {
        "curve_file": curve_file,
        "task": task,
        "series_index": series_index,
        "curve_label": curve_label,
        "secondary_series_index": secondary_series_index,
        "secondary_curve_label": secondary_curve_label,
        "x_query": x_query,
        "range_a": range_a,
        "range_b": range_b,
        "x_center": x_center,
        "fwhm_deg": fwhm_deg,
        "prominence_fraction": prominence_fraction,
        "x_ranges": x_ranges,
        "peak_model": peak_model,
        "max_peaks": max_peaks,
        "top_n": top_n,
        "d_range": d_range,
        "g_range": g_range,
        "analysis_type": analysis_type,
        "wavelength_A": wavelength_A,
        "shape_factor_k": shape_factor_k,
        "instrument_fwhm_deg": instrument_fwhm_deg,
        "ratio_mode": ratio_mode,
        "baseline_method": baseline_method,
        "baseline_parameter": baseline_parameter,
        "current_a": current_a,
        "sample_mass_g": sample_mass_g,
        "time_unit": time_unit,
        "voltage_unit": voltage_unit,
        "voltage_range": voltage_range,
        "frequency_hz": frequency_hz,
        "branch": branch,
    }
    try:
        loaded = _load_curve_series(
            curve_file,
            series_index,
            series_label=curve_label,
        )
    except Exception as exc:
        return _ok(
            "analyze_curve_file", params,
            {"error": f"{type(exc).__name__}: {exc}"}, "numpy/scipy",
        )
    points = np.asarray(loaded["points"], dtype=float)
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) < 3:
        return _ok(
            "analyze_curve_file", params,
            {"error": "need at least three finite points"}, "numpy/scipy",
        )
    x, y = points[:, 0], points[:, 1]
    # ##20261220 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # Preserve source order for point-aligned auxiliary arrays such as the EIS
    # frequency vector.  General curve calculations below still use x-sorted
    # arrays; circuit fitting aligns frequency and impedance together internally.
    source_order_x, source_order_y = x.copy(), y.copy()
    order = np.argsort(x)
    xs, ys = x[order], y[order]
    coordinate_space = loaded["coordinate_space"]
    x_span = float(xs.max() - xs.min())
    y_span = float(ys.max() - ys.min())
    base = {
        "series_label": loaded.get("label"),
        "coordinate_space": coordinate_space,
        "n_points": int(len(points)),
        "x_min": round(float(xs.min()), 6),
        "x_max": round(float(xs.max()), 6),
        "y_min": round(float(ys.min()), 6),
        "y_max": round(float(ys.max()), 6),
        "source_file": loaded["source_file"],
    }

    if task == "summary":
        trapezoid = getattr(np, "trapezoid", np.trapz)
        result = {
            **base,
            "start": [float(xs[0]), float(ys[0])],
            "end": [float(xs[-1]), float(ys[-1])],
            "signed_area_trapezoid": round(float(trapezoid(ys, xs)), 6),
        }
    elif task in {"y_at_x", "interpolate"}:
        if x_query is None:
            return _ok(
                "analyze_curve_file", params,
                {"error": "y_at_x requires x_query"}, "numpy/scipy",
            )
        query = float(x_query)
        if query < float(xs[0]) or query > float(xs[-1]):
            return _ok(
                "analyze_curve_file", params,
                {
                    "error": "x_query outside curve range",
                    "x_min": float(xs[0]),
                    "x_max": float(xs[-1]),
                },
                "numpy/scipy",
            )
        result = {
            **base,
            "x_query": query,
            "y_at_x": round(float(np.interp(query, xs, ys)), 9),
            "method": "linear_interpolation",
        }
    elif task == "argmax_in_range":
        if range_a is None or range_b is None:
            return _ok(
                "analyze_curve_file", params,
                {"error": "argmax_in_range requires range_a and range_b"},
                "numpy/scipy",
            )
        lower, upper = sorted((float(range_a), float(range_b)))
        mask = (xs >= lower) & (xs <= upper)
        if not bool(mask.any()):
            return _ok(
                "analyze_curve_file", params,
                {"error": f"no points in range [{lower}, {upper}]"},
                "numpy/scipy",
            )
        local_x = xs[mask]
        local_y = ys[mask]
        index = int(np.argmax(local_y))
        result = {
            **base,
            "range": [lower, upper],
            "argmax_x": round(float(local_x[index]), 9),
            "maximum_y": round(float(local_y[index]), 9),
        }
    elif task == "y_amplitude":
        result = {
            **base,
            "y_amplitude": round(float(y_span), 9),
            "y_max": round(float(ys.max()), 9),
            "y_min": round(float(ys.min()), 9),
        }
    elif task in {"peaks", "xps_peaks"}:
        signal = -ys if "pixel" in coordinate_space else ys
        prominence = max(y_span * float(prominence_fraction), 1e-12)
        indices, properties = find_peaks(signal, prominence=prominence)
        ranked = sorted(
            zip(indices.tolist(), properties.get("prominences", []).tolist()),
            key=lambda item: float(item[1]),
            reverse=True,
        )[:20]
        result = {
            **base,
            # ##20261219 qing.zhou [PROJECT-ONLY] [BUGFIX]
            # x_real_y_pixel also has an image-space y axis, which was already
            # inverted above; report the same orientation instead of real_y.
            "signal_orientation": (
                "inverted_pixel_y" if "pixel" in coordinate_space else "real_y"
            ),
            "peaks": [
                {
                    "x": round(float(xs[index]), 6),
                    "intensity": round(float(signal[index]), 6),
                    "prominence": round(float(prominence_value), 6),
                }
                for index, prominence_value in sorted(ranked, key=lambda item: xs[item[0]])
            ],
        }
    elif task == "peak_ratio":
        if not x_ranges or len(x_ranges) != 2:
            return _ok(
                "analyze_curve_file", params,
                {"error": "peak_ratio requires exactly two x_ranges"}, "numpy/scipy",
            )
        values = []
        masks = []
        ratio_signal = -ys if "pixel" in coordinate_space else ys
        for lower, upper in x_ranges:
            mask = (xs >= float(lower)) & (xs <= float(upper))
            if not mask.any():
                return _ok(
                    "analyze_curve_file", params,
                    {"error": f"no points in range [{lower}, {upper}]"}, "numpy/scipy",
                )
            values.append(float(ratio_signal[mask].max()))
            masks.append([float(lower), float(upper)])
        if abs(values[1]) <= 1e-12:
            return _ok(
                "analyze_curve_file", params,
                {"error": "second peak intensity is zero"}, "numpy/scipy",
            )
        result = {
            **base,
            "x_ranges": masks,
            "peak_values": [round(value, 6) for value in values],
            "ratio_first_to_second": round(values[0] / values[1], 6),
        }
    elif task == "fwhm_main_peak":
        if "pixel" in coordinate_space or coordinate_space.startswith("normalized"):
            return _ok(
                "analyze_curve_file", params,
                {"error": "fwhm_main_peak requires calibrated real x/y"},
                "numpy/scipy",
            )
        signal = ys
        indices, properties = find_peaks(
            signal,
            prominence=max(y_span * float(prominence_fraction), 1e-12),
        )
        if len(indices):
            prominences = properties.get("prominences")
            if prominences is not None and len(prominences):
                main_index = int(indices[int(np.argmax(prominences))])
            else:
                main_index = int(indices[int(np.argmax(signal[indices]))])
        else:
            main_index = int(np.argmax(signal))
        peak_x = float(xs[main_index])
        fitted = None
        try:
            fitted = _fit_peak_curve(
                xs,
                ys,
                peak_x,
                model=peak_model,
            )
            fwhm = float(fitted["fwhm"])
        except Exception:
            radius = max(x_span * 0.12, 0.25)
            local = np.abs(xs - peak_x) <= radius
            local_x, local_y = xs[local], ys[local]
            baseline = float(np.percentile(local_y, 10))
            half = baseline + (float(local_y.max()) - baseline) * 0.5
            above = np.flatnonzero(local_y >= half)
            key = "fwhm"
            if len(above) >= 2:
                fwhm = float(local_x[above[-1]] - local_x[above[0]])
            else:
                result = {
                    **base,
                    key: None,
                    "peak_x": peak_x,
                    "error": "could not determine half-height crossings",
                }
                fwhm = None
        if fwhm is not None:
            result = {
                **base,
                "peak_x": round(peak_x, 9),
                "fwhm": round(fwhm, 9),
                "peak_fit": fitted,
            }
    elif task == "raman_top3_peaks":
        if "pixel" in coordinate_space or coordinate_space.startswith("normalized"):
            return _ok(
                "analyze_curve_file", params,
                {"error": "raman_top3_peaks requires calibrated real coordinates"},
                "numpy/scipy",
            )
        indices, properties = find_peaks(
            ys,
            prominence=max(y_span * max(0.02, float(prominence_fraction)), 1e-12),
        )
        prominences = properties.get("prominences", np.zeros(len(indices)))
        ranked = sorted(
            zip(indices.tolist(), prominences.tolist()),
            key=lambda item: float(item[1]),
            reverse=True,
        )[:max(1, min(20, int(top_n)))]
        peak_positions = sorted(float(xs[index]) for index, _ in ranked)
        result = {
            **base,
            "top_peaks_x": [round(value, 9) for value in peak_positions],
            "ranked_by": "prominence",
        }
    elif task == "raman_id_ig_ratio":
        if "pixel" in coordinate_space or coordinate_space.startswith("normalized"):
            return _ok(
                "analyze_curve_file", params,
                {"error": "raman_id_ig_ratio requires calibrated real coordinates"},
                "numpy/scipy",
            )
        mode = str(ratio_mode or "height").strip().lower()
        if mode not in {"height", "area"}:
            return _ok(
                "analyze_curve_file", params,
                {
                    "error": "ratio_mode must be height or area",
                    "supported": ["height", "area"],
                },
                "numpy/scipy",
            )
        baseline_mode = str(baseline_method or "none").strip().lower()
        if baseline_mode not in {
            "none", "linear_endpoints", "percentile_10"
        }:
            return _ok(
                "analyze_curve_file", params,
                {
                    "error": (
                        "baseline_method must be none, "
                        "linear_endpoints or percentile_10"
                    )
                },
                "numpy/scipy",
            )
        d_lower, d_upper = d_range or [1250.0, 1450.0]
        g_lower, g_upper = g_range or [1500.0, 1700.0]
        d_mask = (xs >= float(d_lower)) & (xs <= float(d_upper))
        g_mask = (xs >= float(g_lower)) & (xs <= float(g_upper))
        if not bool(d_mask.any()) or not bool(g_mask.any()):
            return _ok(
                "analyze_curve_file", params,
                {
                    "error": "Raman D/G ranges contain no points",
                    "d_range": [d_lower, d_upper],
                    "g_range": [g_lower, g_upper],
                },
                "numpy/scipy",
            )
        def _window_signal(mask):
            window_x = xs[mask]
            window_y = ys[mask]
            if baseline_mode == "linear_endpoints" and len(window_x) >= 2:
                baseline = np.interp(
                    window_x,
                    [window_x[0], window_x[-1]],
                    [window_y[0], window_y[-1]],
                )
            elif baseline_mode == "percentile_10":
                baseline = np.full_like(window_y, float(np.percentile(window_y, 10)))
            else:
                baseline = np.zeros_like(window_y)
            corrected = window_y - baseline
            peak = max(0.0, float(corrected.max()))
            area = float(
                getattr(np, "trapezoid", np.trapz)(
                    np.maximum(corrected, 0.0),
                    window_x,
                )
            ) if len(window_x) >= 2 else 0.0
            return peak, area

        d_peak, d_area = _window_signal(d_mask)
        g_peak, g_area = _window_signal(g_mask)
        d_value = d_area if mode == "area" else d_peak
        g_value = g_area if mode == "area" else g_peak
        if abs(g_value) <= 1e-12:
            return _ok(
                "analyze_curve_file", params,
                {"error": "G peak value is zero"}, "numpy/scipy",
            )
        result = {
            **base,
            "d_range": [float(d_lower), float(d_upper)],
            "g_range": [float(g_lower), float(g_upper)],
            "ratio_mode": mode,
            "baseline_method": baseline_mode,
            "d_peak": round(d_peak, 9),
            "g_peak": round(g_peak, 9),
            "d_area": round(d_area, 9),
            "g_area": round(g_area, 9),
            "id_ig_ratio": round(d_value / g_value, 9),
        }
    elif task == "fit_peaks":
        signal = -ys if "pixel" in coordinate_space else ys
        prominence = max(y_span * float(prominence_fraction), 1e-12)
        indices, properties = find_peaks(signal, prominence=prominence)
        ranked = sorted(
            zip(indices.tolist(), properties.get("prominences", []).tolist()),
            key=lambda item: float(item[1]),
            reverse=True,
        )[:max(1, min(50, int(max_peaks)))]
        fitted = []
        for index, _ in sorted(ranked, key=lambda item: xs[item[0]]):
            try:
                fitted.append(
                    _fit_peak_curve(
                        xs,
                        signal,
                        float(xs[index]),
                        model=peak_model,
                    )
                )
            except Exception as exc:
                fitted.append({
                    "center": round(float(xs[index]), 6),
                    "model": peak_model,
                    "error": f"{type(exc).__name__}: {exc}",
                })
        result = {
            **base,
            "peak_model": peak_model,
            "fitted_peaks": fitted,
        }
    elif task == "stacked_intensity_offset":
        try:
            secondary = _load_curve_series(
                curve_file,
                secondary_series_index,
                series_label=secondary_curve_label,
            )
        except Exception as exc:
            return _ok(
                "analyze_curve_file", params,
                {"error": f"secondary curve: {type(exc).__name__}: {exc}"},
                "numpy/scipy",
            )
        secondary_points = np.asarray(secondary["points"], dtype=float)
        secondary_points = secondary_points[
            np.isfinite(secondary_points).all(axis=1)
        ]
        if (
            len(secondary_points) < 3
            or "pixel" in coordinate_space
            or coordinate_space.startswith("normalized")
            or "pixel" in secondary["coordinate_space"]
            or secondary["coordinate_space"].startswith("normalized")
        ):
            return _ok(
                "analyze_curve_file", params,
                {"error": "stacked_intensity_offset requires two real curves"},
                "numpy/scipy",
            )
        secondary_y = secondary_points[:, 1]
        lower_baseline = float(np.percentile(ys, 25))
        upper_baseline = float(np.percentile(secondary_y, 25))
        result = {
            **base,
            "lower_curve_label": loaded.get("label"),
            "upper_curve_label": secondary.get("label"),
            "baseline_lower": round(lower_baseline, 9),
            "baseline_upper": round(upper_baseline, 9),
            "offset_upper_minus_lower": round(
                upper_baseline - lower_baseline,
                9,
            ),
            "baseline_method": "median_of_lowest_25_percent",
        }
    elif task == "scherrer_size":
        if coordinate_space not in {"real", "x_real_y_pixel"}:
            return _ok(
                "analyze_curve_file", params,
                {"error": "scherrer_size requires calibrated real coordinates"},
                "numpy/scipy",
                "像素坐标不能用于晶粒尺寸计算",
            )
        try:
            wavelength = float(
                1.5406 if wavelength_A is None else wavelength_A
            )
            shape_factor = float(
                0.9 if shape_factor_k is None else shape_factor_k
            )
            instrument_width = (
                None
                if instrument_fwhm_deg is None
                else float(instrument_fwhm_deg)
            )
        except (TypeError, ValueError):
            return _ok(
                "analyze_curve_file", params,
                {"error": "wavelength_A, shape_factor_k and instrument_fwhm_deg must be numeric"},
                "numpy/scipy",
            )
        if wavelength <= 0 or shape_factor <= 0:
            return _ok(
                "analyze_curve_file", params,
                {"error": "wavelength_A and shape_factor_k must be positive"},
                "numpy/scipy",
            )
        if instrument_width is not None and instrument_width < 0:
            return _ok(
                "analyze_curve_file", params,
                {"error": "instrument_fwhm_deg must be non-negative"},
                "numpy/scipy",
            )
        peak_center = float(x_center) if x_center is not None else None
        width = float(fwhm_deg) if fwhm_deg is not None else None
        fitted_for_peak = None
        if width is None:
            if peak_center is None:
                indices, _ = find_peaks(ys, prominence=max(y_span * 0.08, 1e-12))
                if len(indices) == 0:
                    return _ok(
                        "analyze_curve_file", params,
                        {"error": "no XRD peak found"}, "numpy/scipy",
                    )
                peak_center = float(xs[indices[np.argmax(ys[indices])]])
            try:
                fitted_for_peak = _fit_peak_curve(
                    xs,
                    ys,
                    peak_center,
                    model=peak_model,
                )
                width = float(fitted_for_peak["fwhm"])
            except Exception:
                fitted_for_peak = None
            nearby = np.abs(xs - peak_center) <= max(x_span * 0.12, 0.25)
            local_x, local_y = xs[nearby], ys[nearby]
            if len(local_x) < 5:
                return _ok(
                    "analyze_curve_file", params,
                    {"error": "insufficient points around XRD peak"}, "numpy/scipy",
                )
            if width is None:
                baseline = float(np.percentile(local_y, 10))
                top = float(local_y.max())
                half = baseline + (top - baseline) * 0.5
                above = np.flatnonzero(local_y >= half)
                width = (
                    float(local_x[above[-1]] - local_x[above[0]])
                    if len(above) >= 2
                    else 0.0
                )
        if width is None or width <= 0:
            return _ok(
                "analyze_curve_file", params,
                {"error": "FWHM must be positive"}, "numpy/scipy",
            )
        corrected_width = float(width)
        if instrument_width is not None:
            if instrument_width >= width:
                return _ok(
                    "analyze_curve_file", params,
                    {
                        "error": (
                            "instrument_fwhm_deg must be smaller than "
                            "observed FWHM"
                        )
                    },
                    "numpy/scipy",
                )
            corrected_width = float(
                np.sqrt(max(width ** 2 - instrument_width ** 2, 0.0))
            )
        if corrected_width <= 0:
            return _ok(
                "analyze_curve_file", params,
                {"error": "corrected FWHM must be positive"},
                "numpy/scipy",
            )
        theta = np.deg2rad(float(peak_center) / 2.0)
        if abs(float(np.cos(theta))) <= 1e-12:
            return _ok(
                "analyze_curve_file", params,
                {"error": "2theta is too close to 180 degrees"},
                "numpy/scipy",
            )
        size_nm = (
            shape_factor * wavelength
        ) / (np.deg2rad(corrected_width) * np.cos(theta))
        result = {
            **base,
            "peak_2theta_deg": round(float(peak_center), 6),
            "fwhm_deg": round(float(width), 6),
            "fwhm_deg_observed": round(float(width), 6),
            "fwhm_deg_corrected": round(float(corrected_width), 6),
            "instrument_fwhm_deg": instrument_width,
            "wavelength_A": wavelength,
            "shape_factor_K": shape_factor,
            "crystallite_size_nm": round(float(size_nm), 6),
            "fwhm_source": (
                "explicit"
                if fwhm_deg is not None
                else "fitted"
                if fitted_for_peak is not None
                else "half_height"
            ),
            "peak_fit": fitted_for_peak,
        }
    elif task == "eis_high_freq_intercept":
        if coordinate_space != "real":
            return _ok(
                "analyze_curve_file", params,
                {
                    "error": (
                        "eis_high_freq_intercept requires "
                        "calibrated real coordinates"
                    )
                },
                "numpy/scipy",
                "像素坐标不能用于 EIS 阻抗截距计算",
            )
        left_index = int(np.argmin(xs))
        result = {
            **base,
            "high_frequency_intercept": round(float(xs[left_index]), 9),
            "leftmost_y": round(float(ys[left_index]), 9),
            "definition": "minimum_real_impedance_x",
        }
    elif task == "eis_intercept":
        if coordinate_space != "real":
            return _ok(
                "analyze_curve_file", params,
                {"error": "eis_intercept requires calibrated real coordinates"},
                "numpy/scipy",
                "像素坐标不能用于 EIS 阻抗截距计算",
            )
        crossings = []
        for index in range(len(xs) - 1):
            if ys[index] == 0:
                crossings.append(float(xs[index]))
            elif ys[index] * ys[index + 1] < 0:
                fraction = -ys[index] / (ys[index + 1] - ys[index])
                crossings.append(float(xs[index] + fraction * (xs[index + 1] - xs[index])))
        result = {
            **base,
            "zero_crossings_x": crossings,
            "lowest_positive_intercept": min(
                (value for value in crossings if value >= 0), default=None
            ),
        }
    elif task == "eis_metrics":
        if coordinate_space != "real":
            return _ok(
                "analyze_curve_file", params,
                {
                    "error": (
                        "eis_metrics requires calibrated real Z' and Z'' "
                        "coordinates"
                    )
                },
                "numpy/scipy",
                "只有像素坐标时不能计算 Rs/Rct 或等效电路参数",
            )
        crossings = []
        for index in range(len(xs) - 1):
            if ys[index] == 0:
                crossings.append(float(xs[index]))
            elif ys[index] * ys[index + 1] < 0:
                fraction = -ys[index] / (ys[index + 1] - ys[index])
                crossings.append(
                    float(xs[index] + fraction * (xs[index + 1] - xs[index]))
                )
        positive = sorted(value for value in crossings if value >= 0)
        if not positive and frequency_hz is None:
            return _ok(
                "analyze_curve_file", params,
                {
                    "error": (
                        "eis_metrics requires at least one real-axis "
                        "(y=0) crossing when frequency_hz is unavailable"
                    )
                },
                "numpy/scipy",
                "没有穿过实轴时不能把最小 x 当作 Rs 截距",
            )
        # ##20261220 qing.zhou [PROJECT-ONLY] [BUGFIX]
        # Frequency-domain curves often sample an ideal semicircle without
        # landing exactly on y=0 at either endpoint.  Do not reject a fit-capable
        # curve merely because the geometric crossing heuristic is unavailable.
        metrics = []
        if positive:
            apex_index = int(np.argmax(np.abs(ys)))
            if frequency_hz is None:
                metrics.append({
                    "name": "Rs",
                    "value": round(float(positive[0]), 9),
                    "unit": "ohm",
                    "formula": None,
                    "method": "nyquist_geometric_real_axis_crossing",
                    "confidence": 0.55,
                    "details": {"crossings": [round(v, 9) for v in positive]},
                })
            metrics.append({
                "name": "nyquist_x_at_max_abs_y",
                "value": round(float(xs[apex_index]), 9),
                "unit": "ohm",
                "formula": None,
                "method": "maximum_absolute_imaginary_component_proxy",
                "confidence": 0.50,
                "details": {"y": round(float(ys[apex_index]), 9)},
            })
            if len(positive) >= 2:
                metrics.append({
                    "name": "Rct_geometric_estimate",
                    "value": round(float(positive[-1] - positive[0]), 9),
                    "unit": "ohm",
                    "formula": "low_frequency_intercept - high_frequency_intercept",
                    "method": "two_real_axis_crossings",
                    "confidence": 0.50,
                    "details": {},
                })
        result = {
            **base,
            "real_axis_crossings": [round(value, 9) for value in positive],
            "nyquist_geometry_only": True,
            "metrics": metrics,
            "assumptions": [
                "没有频率轴时只能从 Nyquist 几何交点近似 Rs/Rct，不能验证等效电路",
            ],
            "warnings": [
                "Rct 不是等效电路拟合值；需要频率轴、模型、参数边界和 RMSE/chi-square 才能正式拟合",
            ],
        }
        if frequency_hz is not None:
            from agent.electrochem_metrics import fit_randles_cpe

            circuit_fit = fit_randles_cpe(
                source_order_x,
                source_order_y,
                frequency_hz,
            )
            if circuit_fit.get("error"):
                return _ok(
                    "analyze_curve_file",
                    params,
                    {"error": circuit_fit["error"], **circuit_fit},
                    "numpy/scipy",
                    "等效电路拟合需要逐点频率轴并与曲线点数和顺序一致",
                )
            result.update({
                "circuit_fit": circuit_fit,
                "nyquist_geometry_only": False,
                "assumptions": list(dict.fromkeys([
                    *result["assumptions"],
                    *(circuit_fit.get("assumptions") or []),
                ])),
                "warnings": list(dict.fromkeys(circuit_fit.get("warnings") or [])),
            })
            parameters = circuit_fit.get("parameters") or {}
            for name, unit, key in (
                ("Rs", "ohm", "Rs_ohm"),
                ("Rct", "ohm", "Rct_ohm"),
                ("Q_CPE", "S*s^n", "Q_CPE"),
                ("n_CPE", "dimensionless", "n_CPE"),
            ):
                value = parameters.get(key)
                if value is None:
                    continue
                metrics.append({
                    "name": name,
                    "value": value,
                    "unit": unit,
                    "formula": None,
                    "method": "randles_cpe_complex_nonlinear_least_squares",
                    "confidence": float((circuit_fit.get("fit_quality") or {}).get("r2_complex") or 0.0),
                    "details": {"model": circuit_fit.get("model")},
                })
            result["metrics"] = metrics
    elif task == "gcd_metrics":
        if coordinate_space not in {"real", "x_real_y_pixel"}:
            return _ok(
                "analyze_curve_file", params,
                {
                    "error": (
                        "gcd_metrics requires calibrated real x-axis "
                        "(time) and explicit current_a, sample_mass_g, time_unit"
                    )
                },
                "numpy/scipy",
                "像素/归一化时间不能换算比容量",
            )
        missing = [
            name for name, value in (
                ("current_a", current_a),
                ("sample_mass_g", sample_mass_g),
                ("time_unit", time_unit),
            )
            if value is None or str(value).strip() == ""
        ]
        if missing:
            return _ok(
                "analyze_curve_file", params,
                {
                    "error": f"gcd_metrics requires: {', '.join(missing)}",
                    "missing": missing,
                },
                "numpy/scipy",
                "缺少真实电流、活性物质质量或时间单位时拒绝计算容量",
            )
        try:
            current = float(current_a)
            mass_g = float(sample_mass_g)
        except (TypeError, ValueError):
            return _ok(
                "analyze_curve_file", params,
                {"error": "current_a and sample_mass_g must be numeric"},
                "numpy/scipy",
            )
        if current <= 0 or mass_g <= 0:
            return _ok(
                "analyze_curve_file", params,
                {"error": "current_a and sample_mass_g must be positive"},
                "numpy/scipy",
            )
        time_scale = {
            "s": 1.0,
            "sec": 1.0,
            "second": 1.0,
            "seconds": 1.0,
            "min": 60.0,
            "minute": 60.0,
            "minutes": 60.0,
            "h": 3600.0,
            "hr": 3600.0,
            "hour": 3600.0,
            "hours": 3600.0,
        }.get(str(time_unit).strip().lower())
        if time_scale is None:
            return _ok(
                "analyze_curve_file", params,
                {"error": "time_unit must be s, min or h"},
                "numpy/scipy",
            )
        branch_mode = str(branch or "full").strip().lower()
        if branch_mode != "full":
            from agent.electrochem_metrics import calculate_gcd_branches

            branch_result = calculate_gcd_branches(
                xs,
                ys,
                coordinate_space=coordinate_space,
                current_a=current,
                sample_mass_g=mass_g,
                time_unit=time_unit,
                voltage_unit=voltage_unit,
                branch=branch_mode,
                voltage_range=voltage_range,
                x_ranges=x_ranges,
            )
            if branch_result.get("error"):
                return _ok(
                    "analyze_curve_file",
                    params,
                    {"error": branch_result["error"], **branch_result},
                    "numpy/scipy",
                    "充放电支路与库仑效率需要显式时间区间和真实参数",
                )
            branch_metrics = []
            selected_record = None
            if branch_mode == "both":
                charge = branch_result.get("charge") or {}
                discharge = branch_result.get("discharge") or {}
                branch_metrics.extend([
                    {
                        "name": "charge_specific_capacity",
                        "value": charge.get("specific_capacity_mAh_g"),
                        "unit": "mAh/g",
                        "formula": "I * delta_t_charge / (3.6 * m)",
                        "method": "explicit_charge_interval_integral",
                        "confidence": 0.70 if coordinate_space == "real" else 0.55,
                        "details": {"duration_s": charge.get("duration_s")},
                    },
                    {
                        "name": "discharge_specific_capacity",
                        "value": discharge.get("specific_capacity_mAh_g"),
                        "unit": "mAh/g",
                        "formula": "I * delta_t_discharge / (3.6 * m)",
                        "method": "explicit_discharge_interval_integral",
                        "confidence": 0.70 if coordinate_space == "real" else 0.55,
                        "details": {"duration_s": discharge.get("duration_s")},
                    },
                ])
                if branch_result.get("coulombic_efficiency_percent") is not None:
                    branch_metrics.append({
                        "name": "coulombic_efficiency",
                        "value": branch_result["coulombic_efficiency_percent"],
                        "unit": "%",
                        "formula": "Q_discharge / Q_charge * 100",
                        "method": "explicit_charge_discharge_intervals",
                        "confidence": 0.68,
                        "details": {},
                    })
                selected_record = discharge
            else:
                selected_record = branch_result.get(branch_mode) or {}
                branch_metrics.append({
                    "name": f"{branch_mode}_specific_capacity",
                    "value": selected_record.get("specific_capacity_mAh_g"),
                    "unit": "mAh/g",
                    "formula": "I * delta_t / (3.6 * m)",
                    "method": f"explicit_{branch_mode}_interval_integral",
                    "confidence": 0.70 if coordinate_space == "real" else 0.55,
                    "details": {"duration_s": selected_record.get("duration_s")},
                })
            result = {
                **base,
                **branch_result,
                "metrics": branch_metrics,
                "duration_s": selected_record.get("duration_s"),
                "specific_capacity_mAh_g": selected_record.get("specific_capacity_mAh_g"),
                "energy_density_Wh_kg": selected_record.get("energy_density_Wh_kg"),
            }
            return _ok(
                "analyze_curve_file",
                params,
                result,
                "numpy/scipy",
                "支路容量与库仑效率按调用者显式区间和恒流假设计算",
            )
        selected = np.ones_like(xs, dtype=bool)
        if voltage_range and len(voltage_range) == 2:
            lower, upper = sorted(float(v) for v in voltage_range)
            selected = (ys >= lower) & (ys <= upper)
            if int(selected.sum()) < 2:
                return _ok(
                    "analyze_curve_file", params,
                    {"error": "voltage_range contains fewer than two points"},
                    "numpy/scipy",
                )
        selected_x = xs[selected]
        selected_y = ys[selected]
        duration_s = float(selected_x.max() - selected_x.min()) * time_scale
        capacity_mah_g = current * duration_s / (3.6 * mass_g)
        metrics = [
            {
                "name": "specific_capacity",
                "value": round(capacity_mah_g, 6),
                "unit": "mAh/g",
                "formula": "I * delta_t / (3.6 * m)",
                "method": "galvanostatic_integral_full_span",
                "confidence": 0.70 if coordinate_space == "real" else 0.55,
                "details": {
                    "current_A": current,
                    "sample_mass_g": mass_g,
                    "duration_s": round(duration_s, 6),
                },
            },
        ]
        assumptions = [
            "比容量按所选时间区间的总电荷 IΔt/(3.6m) 计算；未区分充电/放电支路",
        ]
        warnings = [
            "全曲线积分不等于可逆比容量；需要分别选择放电支路或截止电压区间",
        ]
        energy_wh_kg = None
        if coordinate_space == "real" and voltage_unit:
            voltage_scale = {
                "v": 1.0,
                "volt": 1.0,
                "volts": 1.0,
                "mv": 1e-3,
                "millivolt": 1e-3,
                "millivolts": 1e-3,
            }.get(str(voltage_unit).strip().lower())
            if voltage_scale is None:
                return _ok(
                    "analyze_curve_file", params,
                    {"error": "voltage_unit must be V or mV"},
                    "numpy/scipy",
                )
            energy_j = abs(
                float(
                    getattr(np, "trapezoid", np.trapz)(
                        selected_y * voltage_scale,
                        selected_x * time_scale,
                    )
                )
                * current
            )
            energy_wh_kg = energy_j / (3.6 * mass_g)
            metrics.append({
                "name": "energy_density",
                "value": round(energy_wh_kg, 6),
                "unit": "Wh/kg",
                "formula": "integral(I * V * dt) / (3.6 * m)",
                "method": "galvanostatic_integral_full_span",
                "confidence": 0.65,
                "details": {},
            })
        if coordinate_space != "real":
            warnings.append("Y 轴仍是像素值；仅报告比容量，不报告能量密度")
        result = {
            **base,
            "metrics": metrics,
            "duration_s": round(duration_s, 6),
            "specific_capacity_mAh_g": round(capacity_mah_g, 6),
            "energy_density_Wh_kg": (
                round(energy_wh_kg, 6)
                if energy_wh_kg is not None
                else None
            ),
            "branch_scope": "full_curve_integral",
            "assumptions": assumptions,
            "warnings": warnings,
        }
    elif task == "xps_deconvolution":
        from agent.xps_analysis import fit_xps_spectrum

        signal = -ys if "pixel" in coordinate_space else ys
        fitted = fit_xps_spectrum(
            xs,
            signal,
            coordinate_space=coordinate_space,
            baseline_method=baseline_method,
            baseline_parameter=baseline_parameter,
            component_ranges=x_ranges,
            peak_model=peak_model,
            max_peaks=max_peaks,
        )
        if fitted.get("error"):
            return _ok(
                "analyze_curve_file",
                params,
                {"error": fitted["error"], **fitted},
                "numpy/scipy",
                "XPS 分峰需要真实结合能横轴、明确基线/峰形和人工化学约束",
            )
        result = {**base, **fitted}
    else:
        return _ok(
            "analyze_curve_file", params,
            {
                "error": "unsupported_task",
                "supported": [
                    "summary", "y_at_x", "argmax_in_range",
                    "y_amplitude", "peaks", "fit_peaks",
                    "fwhm_main_peak", "peak_ratio",
                    "raman_top3_peaks", "raman_id_ig_ratio",
                    "stacked_intensity_offset", "scherrer_size",
                    "eis_intercept", "eis_high_freq_intercept",
                    "eis_metrics", "gcd_metrics", "xps_peaks",
                    "xps_deconvolution",
                ],
            },
            "numpy/scipy",
        )
    return _ok(
        "analyze_curve_file", params, result, "numpy/scipy",
        "计算只基于所选曲线的坐标和显式参数；峰识别与 FWHM 对采样密度和基线敏感",
    )


def analyze_curve_file(
    curve_file: str,
    task: str = "peaks",
    series_index: int = 0,
    curve_label: str | None = None,
    secondary_series_index: int = 1,
    secondary_curve_label: str | None = None,
    x_query: float | None = None,
    range_a: float | None = None,
    range_b: float | None = None,
    x_center: float | None = None,
    fwhm_deg: float | None = None,
    prominence_fraction: float = 0.08,
    x_ranges: list[list[float]] | None = None,
    peak_model: str = "pseudo_voigt",
    max_peaks: int = 10,
    top_n: int = 3,
    d_range: list[float] | None = None,
    g_range: list[float] | None = None,
    analysis_type: str | None = None,
    wavelength_A: float | None = None,
    shape_factor_k: float | None = None,
    instrument_fwhm_deg: float | None = None,
    ratio_mode: str = "height",
    baseline_method: str = "none",
    baseline_parameter: float | None = None,
    current_a: float | None = None,
    sample_mass_g: float | None = None,
    time_unit: str | None = None,
    voltage_unit: str | None = None,
    voltage_range: list[float] | None = None,
    frequency_hz: list[float] | None = None,
    branch: str = "full",
) -> dict:
    """Analyze one calibrated/partial curve and attach a units-aware contract.

    Legacy flat keys are preserved. ``analysis_contract`` adds explicit units,
    formulas, assumptions, warnings and a status such as ``insufficient_input``
    when a physical calculation would be misleading.
    """
    from agent.materials_metrics import contract_from_curve_result

    envelope = _analyze_curve_file_impl(
        curve_file=curve_file,
        task=task,
        series_index=series_index,
        curve_label=curve_label,
        secondary_series_index=secondary_series_index,
        secondary_curve_label=secondary_curve_label,
        x_query=x_query,
        range_a=range_a,
        range_b=range_b,
        x_center=x_center,
        fwhm_deg=fwhm_deg,
        prominence_fraction=prominence_fraction,
        x_ranges=x_ranges,
        peak_model=peak_model,
        max_peaks=max_peaks,
        top_n=top_n,
        d_range=d_range,
        g_range=g_range,
        analysis_type=analysis_type,
        wavelength_A=wavelength_A,
        shape_factor_k=shape_factor_k,
        instrument_fwhm_deg=instrument_fwhm_deg,
        ratio_mode=ratio_mode,
        baseline_method=baseline_method,
        baseline_parameter=baseline_parameter,
        current_a=current_a,
        sample_mass_g=sample_mass_g,
        time_unit=time_unit,
        voltage_unit=voltage_unit,
        voltage_range=voltage_range,
        frequency_hz=frequency_hz,
        branch=branch,
    )
    raw = envelope.get("result")
    if not isinstance(raw, dict):
        raw = {}
        envelope["result"] = raw
    # ##20261219 qing.zhou [PROJECT-ONLY] [BUGFIX]
    # Early validation branches return an error before copying the `base`
    # fields.  Recover coordinate_space from the same series loader so the
    # analysis contract and research-readiness evidence stay traceable.
    coordinate_space = str(raw.get("coordinate_space") or "").strip()
    if not coordinate_space:
        try:
            loaded = _load_curve_series(
                curve_file,
                series_index,
                series_label=curve_label,
            )
            coordinate_space = str(
                loaded.get("coordinate_space") or "unknown"
            )
        except Exception:
            coordinate_space = "unknown"
        raw["coordinate_space"] = coordinate_space
    contract = contract_from_curve_result(
        task=task,
        params={
            "analysis_type": analysis_type,
            "x_query": x_query,
            "range_a": range_a,
            "range_b": range_b,
            "x_center": x_center,
            "fwhm_deg": fwhm_deg,
            "wavelength_A": wavelength_A,
            "shape_factor_k": shape_factor_k,
            "instrument_fwhm_deg": instrument_fwhm_deg,
            "ratio_mode": ratio_mode,
            "baseline_method": baseline_method,
            "baseline_parameter": baseline_parameter,
            "current_a": current_a,
            "sample_mass_g": sample_mass_g,
            "time_unit": time_unit,
            "voltage_unit": voltage_unit,
            "voltage_range": voltage_range,
            "frequency_hz": frequency_hz,
            "branch": branch,
            "d_range": d_range,
            "g_range": g_range,
        },
        raw_result=raw,
        coordinate_space=coordinate_space,
        source_file=str(raw.get("source_file") or curve_file),
    )
    raw["analysis_contract"] = contract
    raw["research_readiness"] = contract.get("research_readiness")
    raw["status"] = contract["status"]
    raw["review_required"] = contract["review_required"]
    envelope["status"] = {
        "ok": "ok",
        "degraded": "degraded",
        "insufficient_input": "needs_review",
        "error": "error",
    }.get(str(contract.get("status")), "needs_review")
    envelope["review_required"] = bool(contract.get("review_required"))
    return envelope


# ---------- 工具注册表（供 MCP server / Agent 路由）----------
TOOLS = {
    "analyze_structure": analyze_structure,
    "validate_units": validate_units,
    "validate_charge": validate_charge,
    "validate_recipe_record": validate_recipe_record,
    "build_crystal": build_crystal,
    "predict_xrd_peaks": predict_xrd_peaks,
    "match_xrd_phases": match_xrd_phases,
    "analyze_image": analyze_image,
    "detect_image_type": detect_image_type,
    "analyze_xrd_image": analyze_xrd_image,
    "dft_interface": dft_interface,
    "md_interface": md_interface,
    "analyze_curve_file": analyze_curve_file,
}

mcp = make_server("materials-calc")
register_tools(mcp, TOOLS)


def demo() -> None:
    import json

    print("材料计算工具自测：")
    tests = [
        ("analyze_structure", {"formula": "LiCoO2"}),
        (
            "validate_units",
            {
                "value": 350,
                "unit": "mAh/g",
                "expected_dimension": "mAh/g",
            },
        ),
        (
            "validate_charge",
            {
                "formula": "LiCoO2",
                "oxidation_states": {"Li": 1, "Co": 3, "O": -2},
            },
        ),
        ("build_crystal", {"structure": "fcc", "element": "Cu"}),
        ("predict_xrd_peaks", {"formula": "NaCl", "a": 5.64}),
        ("dft_interface", {"formula": "Si"}),
        ("md_interface", {"formula": "Cu"}),
    ]
    for name, kwargs in tests:
        r = TOOLS[name](**kwargs)
        print(f"  {name}: engine={r['source']} / {str(r['result'])[:100]}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "demo":
        demo()
    else:
        run_stdio(mcp)
