"""Read-only JARVIS-DFT adapter for the audited local JSON archive."""
from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
import json
import os
from pathlib import Path
import sqlite3
from typing import Any
import zipfile
import zlib

from matcurvs_patch.data_governance.external_data_audit import iter_json_array_objects
from materials_data_service.contracts import (
    AdapterResult,
    MaterialsDataError,
    ensure_limit,
    finite_number,
    make_record,
    relative_project_path,
    source_value_unavailable,
)


INDEX_SCHEMA_VERSION = "jarvis-compressed-record-index-v1"
PROPERTY_UNITS: dict[str, str] = {
    "optb88vdw_bandgap": "eV",
    "mbj_bandgap": "eV",
    "hse_gap": "eV",
    "formation_energy_peratom": "eV/atom",
    "density": "g/cm^3",
    "bulk_modulus_kv": "GPa",
    "shear_modulus_gv": "GPa",
    "slme": "%",
    "spillage": "dimensionless",
    "encut": "eV",
    "magmom_oszicar": "mu_B",
    "nat": "count",
    "ehull": "pending_review",
}
_PENDING_UNIT_PROPERTIES = frozenset({"ehull"})


class JarvisAdapter:
    """Read the selected JDFT-3D version without merging other JARVIS datasets."""

    dataset_id = "jarvis"

    def __init__(
        self,
        *,
        raw_path: str | Path,
        project_root: str | Path,
        registry_record: Mapping[str, Any],
        index_path: str | Path | None = None,
    ):
        self.raw_path = Path(raw_path).expanduser().resolve()
        self.project_root = Path(project_root).expanduser().resolve()
        self.registry_record = dict(registry_record)
        self.index_path = (
            Path(index_path).expanduser().resolve() if index_path is not None else None
        )
        self._sqlite_ready = False
        self.index_built = False

    @property
    def source_version(self) -> str | None:
        return str(self.registry_record.get("version") or "") or None

    def _ensure_available(self) -> None:
        if not self.raw_path.is_file():
            raise MaterialsDataError(
                "local_asset_missing",
                f"JARVIS archive is missing: {relative_project_path(self.raw_path, self.project_root)}",
            )

    def _json_member(self) -> str:
        self._ensure_available()
        with zipfile.ZipFile(self.raw_path) as archive:
            names = sorted(
                name
                for name in archive.namelist()
                if name.lower().endswith(".json") and not name.endswith("/")
            )
        if len(names) != 1:
            raise MaterialsDataError(
                "jarvis_member_invalid",
                f"expected exactly one JSON member in JARVIS archive, found {len(names)}",
            )
        return names[0]

    def _signature(self) -> dict[str, Any]:
        stat = self.raw_path.stat()
        return {
            "schema": INDEX_SCHEMA_VERSION,
            "source_size": stat.st_size,
            "source_mtime_ns": stat.st_mtime_ns,
            "member": self._json_member(),
        }

    def _stream_rows(self) -> Iterator[dict[str, Any]]:
        member = self._json_member()
        with zipfile.ZipFile(self.raw_path) as archive:
            with archive.open(member, "r") as payload:
                for row in iter_json_array_objects(payload):
                    if isinstance(row, Mapping):
                        yield dict(row)

    def _build_sqlite_index(self) -> None:
        assert self.index_path is not None
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.index_path.with_name(
            f".{self.index_path.name}.{os.getpid()}.tmp"
        )
        if temporary.exists():
            temporary.unlink()
        connection = sqlite3.connect(temporary)
        try:
            connection.execute("PRAGMA journal_mode=OFF")
            connection.execute("PRAGMA synchronous=OFF")
            connection.execute(
                "CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
            )
            connection.execute(
                "CREATE TABLE records ("
                "jid TEXT PRIMARY KEY, "
                "formula TEXT, "
                "payload BLOB NOT NULL)"
            )
            connection.execute(
                "CREATE INDEX idx_records_formula "
                "ON records(formula COLLATE NOCASE)"
            )
            for row in self._stream_rows():
                jid = str(row.get("jid") or "").strip()
                if not jid:
                    continue
                formula = str(row.get("formula") or "").strip()
                compact = json.dumps(
                    row,
                    ensure_ascii=False,
                    separators=(",", ":"),
                ).encode("utf-8")
                connection.execute(
                    "INSERT OR REPLACE INTO records VALUES (?, ?, ?)",
                    (jid, formula, zlib.compress(compact, level=6)),
                )
            signature = json.dumps(self._signature(), sort_keys=True)
            connection.execute(
                "INSERT INTO meta(key, value) VALUES ('signature', ?)",
                (signature,),
            )
            connection.commit()
        except Exception:
            connection.close()
            if temporary.exists():
                temporary.unlink()
            raise
        connection.close()
        os.replace(temporary, self.index_path)
        self.index_built = True
        self._sqlite_ready = True

    def _sqlite_cache_valid(self) -> bool:
        if self.index_path is None or not self.index_path.is_file():
            return False
        try:
            connection = sqlite3.connect(self.index_path)
            try:
                row = connection.execute(
                    "SELECT value FROM meta WHERE key='signature'"
                ).fetchone()
            finally:
                connection.close()
            return bool(row and json.loads(row[0]) == self._signature())
        except (OSError, sqlite3.Error, json.JSONDecodeError, TypeError):
            return False

    def _ensure_cache(self) -> None:
        if self.index_path is None or self._sqlite_ready:
            return
        self._ensure_available()
        if not self._sqlite_cache_valid():
            self._build_sqlite_index()
        self._sqlite_ready = True

    @staticmethod
    def _decode_payload(payload: bytes) -> dict[str, Any]:
        row = json.loads(zlib.decompress(payload).decode("utf-8"))
        if not isinstance(row, dict):
            raise MaterialsDataError("source_record_invalid", "JARVIS record is not an object")
        return row

    def _get_row(self, jid: str) -> dict[str, Any] | None:
        self._ensure_available()
        if self.index_path is not None:
            self._ensure_cache()
            connection = sqlite3.connect(self.index_path)
            try:
                row = connection.execute(
                    "SELECT payload FROM records WHERE jid=?",
                    (jid,),
                ).fetchone()
            finally:
                connection.close()
            return self._decode_payload(row[0]) if row else None
        for row in self._stream_rows():
            if str(row.get("jid") or "").strip() == jid:
                return row
        return None

    def _find_formula(self, formula: str, limit: int) -> list[dict[str, Any]]:
        self._ensure_available()
        if self.index_path is not None:
            self._ensure_cache()
            connection = sqlite3.connect(self.index_path)
            try:
                rows = connection.execute(
                    "SELECT payload FROM records "
                    "WHERE formula = ? COLLATE NOCASE "
                    "ORDER BY jid LIMIT ?",
                    (formula, limit),
                ).fetchall()
            finally:
                connection.close()
            return [self._decode_payload(row[0]) for row in rows]
        found: list[dict[str, Any]] = []
        for row in self._stream_rows():
            if str(row.get("formula") or "").strip().casefold() == formula.casefold():
                found.append(row)
                if len(found) >= limit:
                    break
        return found

    def _provenance(self) -> dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "source_path": relative_project_path(self.raw_path, self.project_root),
            "audit_report_path": self.registry_record.get("local_raw_audit_report_path"),
            "registry_status": self.registry_record.get("registry_status"),
            "service_exposure_allowed": self.registry_record.get(
                "service_exposure_allowed"
            ) is True,
        }

    @staticmethod
    def _identity_details(row: Mapping[str, Any]) -> dict[str, Any]:
        atoms = row.get("atoms")
        atoms = atoms if isinstance(atoms, Mapping) else {}
        abc = atoms.get("abc")
        angles = atoms.get("angles")
        lattice_parameters = None
        if isinstance(abc, list) and isinstance(angles, list):
            lattice_parameters = {
                "abc": abc,
                "angles": angles,
                "unit": "angstrom_degree",
            }
        return {
            "formula": row.get("formula"),
            "crystal_system": row.get("crys"),
            "space_group_symbol": row.get("spg_symbol"),
            "space_group_number": row.get("spg_number"),
            "lattice_parameters": lattice_parameters,
            "reference": row.get("reference"),
        }

    def _material_record(self, row: Mapping[str, Any], *, trace_id: str) -> dict[str, Any]:
        identity = self._identity_details(row)
        return make_record(
            material_id=str(row.get("jid") or ""),
            source=self.dataset_id,
            source_version=self.source_version,
            property_name=None,
            value=None,
            unit=None,
            structure=None,
            calculation_method=str(row.get("func") or "") or None,
            experimental_conditions=None,
            provenance=self._provenance(),
            warnings=(
                "reference_is_cross_source_hint_not_merged_identity",
                "jarvis_version_is_source_scoped",
            ),
            trace_id=trace_id,
            details={
                **identity,
                "identity": identity,
                "dimensionality": row.get("dimensionality"),
            },
        )

    def query_material(
        self,
        identifier: str,
        *,
        trace_id: str,
        limit: int = 20,
    ) -> AdapterResult:
        limit = ensure_limit(limit)
        text = str(identifier or "").strip()
        if not text:
            raise MaterialsDataError("invalid_material_query", "material identifier is empty")
        row = self._get_row(text)
        rows = [row] if row is not None else self._find_formula(text, limit)
        records = [self._material_record(item, trace_id=trace_id) for item in rows]
        return AdapterResult(
            records=records,
            warnings=[] if records else ["material_not_found_in_jarvis"],
            status="ok" if records else "not_found",
        )

    def get_material_properties(
        self,
        material_id: str,
        *,
        trace_id: str,
        properties: Iterable[str] | None = None,
    ) -> AdapterResult:
        text = str(material_id or "").strip()
        if not text:
            raise MaterialsDataError("invalid_material_query", "material identifier is empty")
        row = self._get_row(text)
        if row is None:
            return AdapterResult(
                records=[],
                warnings=["material_not_found_in_jarvis"],
                status="not_found",
            )
        requested = list(PROPERTY_UNITS) if properties is None else [
            str(item).strip() for item in properties if str(item).strip()
        ]
        records: list[dict[str, Any]] = []
        warnings: list[str] = []
        identity = self._identity_details(row)
        for property_name in requested:
            if property_name not in PROPERTY_UNITS:
                warnings.append(f"property_not_supported_by_jarvis:{property_name}")
                continue
            if property_name not in row:
                warnings.append(f"property_absent_in_source_record:{property_name}")
                continue
            raw_value = row.get(property_name)
            value = None if source_value_unavailable(raw_value) else finite_number(raw_value)
            property_warnings: list[str] = []
            unit = PROPERTY_UNITS[property_name]
            if property_name in _PENDING_UNIT_PROPERTIES:
                unit = "pending_review"
                value = None
                property_warnings.append("unit_semantics_pending_review")
            elif value is None:
                property_warnings.append("source_value_unavailable")
            records.append(
                make_record(
                    material_id=text,
                    source=self.dataset_id,
                    source_version=self.source_version,
                    property_name=property_name,
                    value=value,
                    unit=unit,
                    structure=None,
                    calculation_method=str(row.get("func") or "") or None,
                    experimental_conditions=None,
                    provenance=self._provenance(),
                    warnings=property_warnings,
                    trace_id=trace_id,
                    details={
                        **identity,
                        "identity": identity,
                        "raw_value": raw_value,
                        "calculation_functional": row.get("func"),
                    },
                )
            )
        return AdapterResult(
            records=records,
            warnings=warnings,
            status="ok" if records else "not_found",
        )

    @staticmethod
    def _normalized_structure(row: Mapping[str, Any]) -> dict[str, Any] | None:
        atoms = row.get("atoms")
        if not isinstance(atoms, Mapping):
            return None
        coordinates = atoms.get("coords")
        elements = atoms.get("elements")
        lattice_matrix = atoms.get("lattice_mat")
        if not isinstance(coordinates, list) or not isinstance(elements, list):
            return None
        cartesian = atoms.get("cartesian")
        coordinate_mode = (
            "cartesian"
            if cartesian is True
            else "fractional"
            if cartesian is False
            else "unspecified"
        )
        coordinate_unit = (
            "angstrom"
            if coordinate_mode == "cartesian"
            else "fractional"
            if coordinate_mode == "fractional"
            else None
        )
        coordinate_values = coordinates
        sites: list[dict[str, Any]] = []
        for index, element in enumerate(elements):
            site: dict[str, Any] = {"element": str(element)}
            if index < len(coordinate_values) and isinstance(coordinate_values[index], list):
                site["coordinates"] = coordinate_values[index]
            sites.append(site)
        return {
            "lattice_matrix": lattice_matrix,
            "lattice_parameters": {
                "abc": atoms.get("abc"),
                "angles": atoms.get("angles"),
            },
            "sites": sites,
            "coordinate_mode": coordinate_mode,
            "coordinate_unit": coordinate_unit,
            "lattice_unit": "angstrom",
            "angles_unit": "degree",
        }

    def get_crystal_structure(
        self,
        material_id: str,
        *,
        trace_id: str,
    ) -> AdapterResult:
        text = str(material_id or "").strip()
        if not text:
            raise MaterialsDataError("invalid_material_query", "material identifier is empty")
        row = self._get_row(text)
        if row is None:
            return AdapterResult(
                records=[],
                warnings=["material_not_found_in_jarvis"],
                status="not_found",
            )
        structure = self._normalized_structure(row)
        warnings: list[str] = []
        if structure is None:
            warnings.append("structure_absent_or_incomplete_in_source_record")
            return AdapterResult(records=[], warnings=warnings, status="not_found")
        record = make_record(
            material_id=text,
            source=self.dataset_id,
            source_version=self.source_version,
            property_name="structure",
            value=None,
            unit=None,
            structure=structure,
            calculation_method=str(row.get("func") or "") or None,
            experimental_conditions=None,
            provenance=self._provenance(),
            warnings=warnings,
            trace_id=trace_id,
            details={
                **self._identity_details(row),
                "structure_format": "jarvis_atoms_normalized_v1",
                "source_structure_field": "atoms",
            },
        )
        return AdapterResult(records=[record], warnings=warnings, status="ok")
