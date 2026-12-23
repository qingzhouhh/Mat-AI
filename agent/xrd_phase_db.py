"""Local CIF phase database and optional Materials Project adapter."""
# ##20261214 qing.zhou [PROJECT-ONLY]
# This is not part of official MatCurvs. Formula-only placeholder cells were
# removed because a formula does not define a crystal structure.
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from pymatgen.core import Composition, Structure

ROOT = Path(__file__).resolve().parents[1]
RUNTIME_STRUCTURES_ROOT = ROOT / "data" / "structures"
BUNDLED_STRUCTURES_ROOT = ROOT / "agent" / "resources" / "xrd"
# Backwards-compatible names for callers that inspect the runtime location.
STRUCTURES_ROOT = RUNTIME_STRUCTURES_ROOT
CATALOG_PATH = RUNTIME_STRUCTURES_ROOT / "phase_catalog.json"


def _active_catalog_path() -> Path:
    """Prefer an operator-provided catalog, then the bundled public baseline."""
    if CATALOG_PATH.is_file():
        return CATALOG_PATH
    return BUNDLED_STRUCTURES_ROOT / "phase_catalog.json"


class XRDPhaseError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def load_phase_catalog() -> dict[str, Any]:
    catalog_path = _active_catalog_path()
    if not catalog_path.is_file():
        raise XRDPhaseError(
            "phase_catalog_missing",
            f"物相目录不存在：{CATALOG_PATH} 或 {catalog_path}",
        )
    payload = json.loads(catalog_path.read_text(encoding="utf-8"))
    # Only approved uploads are merged into the default XRD catalog. Pending
    # and rejected CIFs remain visible in /v1/cif/library but cannot affect
    # predictions.
    try:
        from agent.cif_library import approved_library_entries

        approved = approved_library_entries()
    except Exception as exc:
        raise XRDPhaseError(
            "cif_library_unreadable",
            f"本地 CIF 审核库不可读：{type(exc).__name__}",
        ) from exc
    if approved:
        payload = dict(payload)
        payload["phases"] = list(payload.get("phases", [])) + approved
    return payload


def public_phase_catalog() -> dict[str, Any]:
    payload = load_phase_catalog()
    entries = []
    for entry in payload.get("phases", []):
        entries.append({
            key: entry.get(key)
            for key in (
                "id",
                "formula",
                "phase",
                "aliases",
                "available",
                "source",
                "source_id",
                "source_url",
                "license",
                "review_status",
                "structure_type",
                "conditions",
                "space_group",
                "note",
            )
        })
    return {
        "schema_version": payload.get("schema_version"),
        "catalog_id": payload.get("catalog_id"),
        "default_source": payload.get("default_source", "local"),
        "description": payload.get("description"),
        "phases": entries,
        "materials_project": materials_project_status(),
    }


def materials_project_status() -> dict[str, Any]:
    # ##20261218 qing.zhou [API-INTEGRATION]
    # mp-api's optional dependency graph is heavier and currently incomplete in
    # this environment. The general MP transport is REST v2; the XRD adapter
    # reuses that client so "installed" can no longer be confused with "usable".
    from agent.materials_project import materials_project_status as status

    return status()


def canonical_formula(value: str) -> str | None:
    """Normalize capitalization and reduce formula, e.g. SIO2 -> SiO2."""
    from mcp_servers.structure import normalize_formula

    normalized = normalize_formula(str(value or ""))
    if normalized is None:
        return None
    try:
        return Composition(normalized).reduced_formula
    except Exception:
        return None


def resolve_local_phase(
    formula: str,
    phase: str | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    canonical = canonical_formula(formula)
    if canonical is None:
        raise XRDPhaseError("invalid_formula", "无法规范化化学式")
    candidates = [
        entry
        for entry in load_phase_catalog().get("phases", [])
        if entry.get("formula") == canonical
    ]
    if not candidates:
        raise XRDPhaseError(
            "unsupported_phase_library",
            "本地物相库没有该化学式的已验证 CIF",
        )

    requested = str(phase or "").strip().casefold()
    if requested:
        for entry in candidates:
            aliases = {
                str(value).casefold()
                for value in (
                    entry.get("phase"),
                    entry.get("id"),
                    *(entry.get("aliases") or []),
                )
                if value
            }
            if requested not in aliases:
                continue
            if not entry.get("available") or not entry.get("cif_file"):
                raise XRDPhaseError(
                    "phase_not_supported",
                    entry.get("note") or "该晶型尚未加入本地已验证 CIF 库",
                )
            return entry, candidates
        raise XRDPhaseError(
            "unknown_phase",
            f"{canonical} 不支持所请求的晶型 {phase}",
        )

    if len(candidates) == 1:
        entry = candidates[0]
        if not entry.get("available") or not entry.get("cif_file"):
            raise XRDPhaseError(
                "phase_not_supported",
                entry.get("note") or "该晶型尚未加入本地已验证 CIF 库",
            )
        return entry, candidates
    raise XRDPhaseError(
        "phase_selection_required",
        f"{canonical} 存在多种晶型，必须明确指定 phase",
    )


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_local_structure(
    entry: dict[str, Any],
) -> tuple[Structure, dict[str, Any]]:
    cif_value = entry.get("cif_file")
    if not cif_value:
        raise XRDPhaseError("cif_missing", "物相目录没有关联 CIF")
    if entry.get("cif_root") == "cif_library":
        from agent.cif_library import active_library_root

        structure_root = active_library_root()
    else:
        structure_root = _active_catalog_path().parent
    cif_path = (structure_root / str(cif_value)).resolve()
    try:
        cif_path.relative_to(structure_root.resolve())
    except ValueError as exc:
        raise XRDPhaseError("cif_path_invalid", "CIF 路径越过物相库根目录") from exc
    if not cif_path.is_file():
        raise XRDPhaseError("cif_missing", f"CIF 文件不存在：{cif_path}")
    expected_hash = str(entry.get("sha256") or "").strip().lower()
    actual_hash = _sha256_file(cif_path).lower()
    if expected_hash and actual_hash != expected_hash:
        raise XRDPhaseError(
            "cif_checksum_mismatch",
            "CIF 文件校验值与物相目录不一致",
        )
    try:
        structure = Structure.from_file(str(cif_path))
    except Exception as exc:
        raise XRDPhaseError(
            "cif_parse_failed",
            f"pymatgen 无法读取 CIF：{type(exc).__name__}",
        ) from exc
    provenance = {
        "source": entry.get("source") or "local-reviewed",
        "source_id": entry.get("source_id"),
        "structure_type": entry.get("structure_type") or "reference_crystal",
        "conditions": entry.get("conditions"),
        "cif_file": str(cif_path.relative_to(structure_root)),
        "sha256": actual_hash,
        "cif_root": entry.get("cif_root") or "structures",
        "license": entry.get("license"),
        "source_url": entry.get("source_url"),
    }
    return structure, provenance


def load_materials_project_structure(
    material_id: str,
    formula: str | None = None,
) -> tuple[Structure, dict[str, Any]]:
    """Fetch a structure only when the user explicitly selects Materials Project."""
    from agent.materials_project import query_materials_project

    identifier = str(material_id or "").strip()
    if not identifier:
        raise XRDPhaseError(
            "material_id_required",
            "Materials Project 来源必须提供 material_id，例如 mp-22862",
        )
    response = query_materials_project(
        material_id=identifier,
        include_structure=True,
    )
    if response.get("status") == "error":
        error = response.get("error") or {}
        code = str(error.get("code") or "materials_project_request_failed")
        detail = str(
            error.get("detail")
            or (response.get("result") or {}).get("detail")
            or "Materials Project 查询失败"
        )
        if code not in {
            "materials_project_not_configured",
            "materials_project_not_found",
            "materials_project_request_failed",
            "materials_project_client_missing",
        }:
            detail = f"Materials Project 查询失败：{detail}"
            code = "materials_project_request_failed"
        raise XRDPhaseError(code, detail)
    data = response.get("result") or {}
    matches = data.get("matches") or []
    if not matches or not isinstance(matches[0].get("structure"), dict):
        raise XRDPhaseError(
            "materials_project_not_found",
            f"Materials Project 未返回 {identifier}",
        )
    match = matches[0]
    try:
        structure = Structure.from_dict(match["structure"])
    except Exception as exc:
        raise XRDPhaseError(
            "materials_project_request_failed",
            f"Materials Project 结构解析失败：{type(exc).__name__}",
        ) from exc
    canonical = canonical_formula(formula) if formula else None
    actual = structure.composition.reduced_formula
    if canonical and canonical != actual:
        raise XRDPhaseError(
            "materials_project_formula_mismatch",
            f"{identifier} 的化学式为 {actual}，与请求的 {canonical} 不一致",
        )
    provenance = {
        "source": "materials_project_rest_v2",
        "source_id": match.get("material_id") or identifier,
        "requested_material_id": identifier,
        "structure_type": "dft_relaxed",
        "conditions": "Materials Project structure snapshot; not an experimental CIF",
        "retrieved_at": data.get("retrieved_at"),
        "api_version": data.get("api_version"),
        "cif_file": None,
        "sha256": None,
    }
    return structure, provenance
