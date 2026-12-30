"""Read-only Materials Project summary adapter backed by local audited JSONL."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
import json
import os
from pathlib import Path
import sqlite3
from typing import Any

from materials_data_service.contracts import (
    AdapterResult,
    MaterialsDataError,
    ensure_limit,
    finite_number,
    make_record,
    relative_project_path,
)


INDEX_SCHEMA_VERSION = "mp-jsonl-offset-index-v1"
PROPERTY_UNITS: dict[str, str] = {
    "band_gap": "eV",
    "energy_above_hull": "eV/atom",
    "formation_energy_per_atom": "eV/atom",
    "density": "g/cm^3",
    "volume": "A^3",
    "total_magnetization": "mu_B",
    "num_sites": "count",
    "is_stable": "dimensionless",
    "is_metal": "dimensionless",
}
_BOOLEAN_PROPERTIES = frozenset({"is_stable", "is_metal"})


class MaterialsProjectAdapter:
    """Query the audited local Materials Project summary without network I/O."""

    dataset_id = "materials_project"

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
        self._memory_offsets: dict[str, int] | None = None
        self._memory_formulas: dict[str, list[str]] | None = None
        self._sqlite_ready = False
        self.index_built = False

    @property
    def source_version(self) -> str | None:
        return str(self.registry_record.get("version") or "") or None

    def _signature(self) -> dict[str, Any]:
        stat = self.raw_path.stat()
        return {
            "schema": INDEX_SCHEMA_VERSION,
            "source_size": stat.st_size,
            "source_mtime_ns": stat.st_mtime_ns,
        }

    def _ensure_available(self) -> None:
        if not self.raw_path.is_file():
            raise MaterialsDataError(
                "local_asset_missing",
                f"Materials Project summary is missing: {relative_project_path(self.raw_path, self.project_root)}",
            )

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
                "CREATE TABLE materials ("
                "material_id TEXT PRIMARY KEY, "
                "formula_pretty TEXT, "
                "byte_offset INTEGER NOT NULL)"
            )
            connection.execute(
                "CREATE INDEX idx_materials_formula "
                "ON materials(formula_pretty COLLATE NOCASE)"
            )
            rows: list[tuple[str, str, int]] = []
            with self.raw_path.open("rb") as handle:
                while True:
                    offset = handle.tell()
                    line = handle.readline()
                    if not line:
                        break
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    material_id = str(row.get("material_id") or "").strip()
                    if not material_id:
                        continue
                    rows.append((
                        material_id,
                        str(row.get("formula_pretty") or ""),
                        offset,
                    ))
                    if len(rows) >= 2000:
                        connection.executemany(
                            "INSERT OR REPLACE INTO materials VALUES (?, ?, ?)",
                            rows,
                        )
                        rows.clear()
            if rows:
                connection.executemany(
                    "INSERT OR REPLACE INTO materials VALUES (?, ?, ?)",
                    rows,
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
            return bool(
                row
                and json.loads(row[0]) == self._signature()
            )
        except (OSError, sqlite3.Error, json.JSONDecodeError, TypeError):
            return False

    def _ensure_index(self) -> None:
        self._ensure_available()
        if self.index_path is not None:
            if not self._sqlite_ready:
                if not self._sqlite_cache_valid():
                    self._build_sqlite_index()
                self._sqlite_ready = True
            return
        if self._memory_offsets is not None:
            return
        offsets: dict[str, int] = {}
        formulas: dict[str, list[str]] = {}
        with self.raw_path.open("rb") as handle:
            while True:
                offset = handle.tell()
                line = handle.readline()
                if not line:
                    break
                if not line.strip():
                    continue
                row = json.loads(line)
                material_id = str(row.get("material_id") or "").strip()
                if not material_id:
                    continue
                offsets[material_id] = offset
                formula = str(row.get("formula_pretty") or "").casefold()
                formulas.setdefault(formula, []).append(material_id)
        self._memory_offsets = offsets
        self._memory_formulas = formulas

    def _offset_for_id(self, material_id: str) -> int | None:
        self._ensure_index()
        if self.index_path is not None:
            connection = sqlite3.connect(self.index_path)
            try:
                row = connection.execute(
                    "SELECT byte_offset FROM materials WHERE material_id=?",
                    (material_id,),
                ).fetchone()
            finally:
                connection.close()
            return int(row[0]) if row else None
        assert self._memory_offsets is not None
        return self._memory_offsets.get(material_id)

    def _formula_ids(self, formula: str, limit: int) -> list[str]:
        self._ensure_index()
        if self.index_path is not None:
            connection = sqlite3.connect(self.index_path)
            try:
                rows = connection.execute(
                    "SELECT material_id FROM materials "
                    "WHERE formula_pretty = ? COLLATE NOCASE "
                    "ORDER BY material_id LIMIT ?",
                    (formula, limit),
                ).fetchall()
            finally:
                connection.close()
            return [str(row[0]) for row in rows]
        assert self._memory_formulas is not None
        return sorted(self._memory_formulas.get(formula.casefold(), []))[:limit]

    def _row_from_offset(self, offset: int) -> dict[str, Any]:
        with self.raw_path.open("rb") as handle:
            handle.seek(offset)
            line = handle.readline()
        row = json.loads(line)
        if not isinstance(row, dict):
            raise MaterialsDataError("source_record_invalid", "MP record is not an object")
        return row

    def _get_row(self, material_id: str) -> dict[str, Any] | None:
        offset = self._offset_for_id(material_id)
        return self._row_from_offset(offset) if offset is not None else None

    def _provenance(self, row: Mapping[str, Any]) -> dict[str, Any]:
        builder_meta = row.get("builder_meta")
        builder_meta = builder_meta if isinstance(builder_meta, Mapping) else {}
        return {
            "dataset_id": self.dataset_id,
            "source_path": relative_project_path(self.raw_path, self.project_root),
            "audit_report_path": self.registry_record.get("local_raw_audit_report_path"),
            "database_version": builder_meta.get("database_version"),
            "registry_status": self.registry_record.get("registry_status"),
            "service_exposure_allowed": self.registry_record.get(
                "service_exposure_allowed"
            ) is True,
        }

    def _row_source_version(self, row: Mapping[str, Any]) -> str | None:
        builder_meta = row.get("builder_meta")
        if isinstance(builder_meta, Mapping):
            version = str(builder_meta.get("database_version") or "").strip()
            if version:
                return version
        return self.source_version

    @staticmethod
    def _identity_details(row: Mapping[str, Any]) -> dict[str, Any]:
        symmetry = row.get("symmetry")
        symmetry = symmetry if isinstance(symmetry, Mapping) else {}
        structure = row.get("structure")
        structure = structure if isinstance(structure, Mapping) else {}
        lattice = structure.get("lattice")
        lattice = lattice if isinstance(lattice, Mapping) else {}
        abc = [lattice.get("a"), lattice.get("b"), lattice.get("c")]
        angles = [lattice.get("alpha"), lattice.get("beta"), lattice.get("gamma")]
        lattice_parameters = None
        if all(value is not None for value in [*abc, *angles]):
            lattice_parameters = {
                "abc": abc,
                "angles": angles,
                "volume": lattice.get("volume"),
                "unit": "angstrom_degree",
            }
        return {
            "formula": row.get("formula_pretty") or row.get("formula"),
            "chemical_system": row.get("chemsys"),
            "crystal_system": symmetry.get("crystal_system"),
            "space_group_symbol": symmetry.get("symbol"),
            "space_group_number": symmetry.get("number"),
            "lattice_parameters": lattice_parameters,
        }

    def _material_record(
        self,
        row: Mapping[str, Any],
        *,
        trace_id: str,
    ) -> dict[str, Any]:
        builder_meta = row.get("builder_meta")
        builder_meta = builder_meta if isinstance(builder_meta, Mapping) else {}
        identity = self._identity_details(row)
        return make_record(
            material_id=str(row.get("material_id") or ""),
            source=self.dataset_id,
            source_version=self._row_source_version(row),
            property_name=None,
            value=None,
            unit=None,
            structure=None,
            calculation_method=None,
            experimental_conditions=None,
            provenance=self._provenance(row),
            warnings=(
                "db_metadata_is_not_calculation_method",
                "formula_identity_is_source_scoped",
            ),
            trace_id=trace_id,
            details={
                **identity,
                "space_group": identity.get("space_group_symbol"),
                "lattice_parameters": identity.get("lattice_parameters"),
                "identity": identity,
                "is_stable": row.get("is_stable"),
                "is_metal": row.get("is_metal"),
                "database_version": builder_meta.get("database_version"),
                "builder_meta": builder_meta,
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
        self._ensure_index()
        rows: list[dict[str, Any]] = []
        row = self._get_row(text)
        if row is not None:
            rows = [row]
        else:
            for material_id in self._formula_ids(text, limit):
                found = self._get_row(material_id)
                if found is not None:
                    rows.append(found)
        records = [self._material_record(item, trace_id=trace_id) for item in rows]
        return AdapterResult(
            records=records,
            warnings=[] if records else ["material_not_found_in_materials_project"],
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
        self._ensure_index()
        row = self._get_row(text)
        if row is None:
            return AdapterResult(
                records=[],
                warnings=["material_not_found_in_materials_project"],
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
                warnings.append(f"property_not_supported_by_materials_project:{property_name}")
                continue
            if property_name not in row:
                warnings.append(f"property_absent_in_source_record:{property_name}")
                continue
            raw_value = row.get(property_name)
            if property_name in _BOOLEAN_PROPERTIES:
                value = raw_value if isinstance(raw_value, bool) else None
            else:
                value = finite_number(raw_value)
            if value is None:
                warnings.append(f"source_value_unavailable:{property_name}")
            records.append(
                make_record(
                    material_id=text,
                    source=self.dataset_id,
                    source_version=self._row_source_version(row),
                    property_name=property_name,
                    value=value,
                    unit=PROPERTY_UNITS[property_name],
                    structure=None,
                    calculation_method=None,
                    experimental_conditions=None,
                    provenance=self._provenance(row),
                    warnings=(
                        ["source_value_unavailable"]
                        if value is None
                        else []
                    ),
                    trace_id=trace_id,
                    details={
                        **identity,
                        "identity": identity,
                        "raw_property_name": property_name,
                    },
                )
            )
        return AdapterResult(
            records=records,
            warnings=warnings,
            status="ok" if records else "not_found",
        )

    def get_crystal_structure(
        self,
        material_id: str,
        *,
        trace_id: str,
    ) -> AdapterResult:
        text = str(material_id or "").strip()
        if not text:
            raise MaterialsDataError("invalid_material_query", "material identifier is empty")
        self._ensure_index()
        row = self._get_row(text)
        if row is None:
            return AdapterResult(
                records=[],
                warnings=["material_not_found_in_materials_project"],
                status="not_found",
            )
        structure = row.get("structure")
        warnings: list[str] = []
        if not isinstance(structure, Mapping):
            warnings.append("structure_absent_in_source_record")
            structure = None
        record = make_record(
            material_id=text,
            source=self.dataset_id,
            source_version=self._row_source_version(row),
            property_name="structure",
            value=None,
            unit=None,
            structure=structure,
            calculation_method=None,
            experimental_conditions=None,
            provenance=self._provenance(row),
            warnings=warnings,
            trace_id=trace_id,
            details={
                **self._identity_details(row),
                "structure_format": "pymatgen_structure_dict" if structure else None,
                "structure_units": "lattice lengths in angstrom; angles in degrees",
                "formula": row.get("formula_pretty") or row.get("formula"),
            },
        )
        return AdapterResult(
            records=[record] if structure is not None else [],
            warnings=warnings,
            status="ok" if structure is not None else "not_found",
        )
