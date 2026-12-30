"""Read-only adapter for the isolated Starrydata2 BatteryMaterials staging."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping
import csv
import gzip
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from materials_data_service.contracts import (
    AdapterResult,
    MaterialsDataError,
    ensure_limit,
    make_record,
    relative_project_path,
)


class Starrydata2Adapter:
    """Query staged experimental curves without changing units or source rows."""

    dataset_id = "starrydata2"

    def __init__(
        self,
        *,
        staging_dir: str | Path,
        project_root: str | Path,
        registry_record: Mapping[str, Any],
        max_limit: int = 500,
    ):
        self.staging_dir = Path(staging_dir).expanduser().resolve()
        self.project_root = Path(project_root).expanduser().resolve()
        self.registry_record = dict(registry_record)
        self.max_limit = max_limit
        self.papers_path = self.staging_dir / "BatteryMaterials_papers.csv.gz"
        self.samples_path = self.staging_dir / "BatteryMaterials_samples.csv.gz"
        self.curves_path = self.staging_dir / "BatteryMaterials_curves.csv.gz"
        self.manifest_path = self.staging_dir / "staging_manifest.json"
        self._papers: dict[str, dict[str, str]] | None = None
        self._samples_by_key: dict[str, dict[str, str]] | None = None
        self._samples_by_id: dict[str, list[dict[str, str]]] | None = None
        self._samples_by_sid: dict[str, list[dict[str, str]]] | None = None
        self._samples_by_doi: dict[str, list[dict[str, str]]] | None = None
        self._samples_by_composition: dict[str, list[dict[str, str]]] | None = None
        self._samples_by_name: dict[str, list[dict[str, str]]] | None = None

    @property
    def source_version(self) -> str | None:
        return str(self.registry_record.get("version") or "") or None

    def _ensure_available(self) -> None:
        missing = [
            path
            for path in (self.papers_path, self.samples_path, self.curves_path)
            if not path.is_file()
        ]
        if missing:
            names = ", ".join(
                relative_project_path(path, self.project_root) for path in missing
            )
            raise MaterialsDataError(
                "local_asset_missing",
                f"Starrydata2 staging file is missing: {names}",
            )

    @staticmethod
    def _iter_gzip_csv(path: Path) -> Iterator[dict[str, str]]:
        with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
            yield from csv.DictReader(handle)

    @staticmethod
    def _sample_key(row: Mapping[str, Any]) -> str:
        return f"{str(row.get('SID') or '').strip()}:{str(row.get('sample_id') or '').strip()}"

    @staticmethod
    def _normalize_composition(value: Any) -> str:
        return re.sub(r"[\s|·-]+", "", str(value or "")).casefold()

    def _load_reference_tables(self) -> None:
        if self._samples_by_key is not None:
            return
        self._ensure_available()
        papers: dict[str, dict[str, str]] = {}
        for row in self._iter_gzip_csv(self.papers_path):
            sid = str(row.get("SID") or "").strip()
            if sid:
                papers[sid] = row
        by_key: dict[str, dict[str, str]] = {}
        by_id: dict[str, list[dict[str, str]]] = defaultdict(list)
        by_sid: dict[str, list[dict[str, str]]] = defaultdict(list)
        by_doi: dict[str, list[dict[str, str]]] = defaultdict(list)
        by_composition: dict[str, list[dict[str, str]]] = defaultdict(list)
        by_name: dict[str, list[dict[str, str]]] = defaultdict(list)
        for row in self._iter_gzip_csv(self.samples_path):
            key = self._sample_key(row)
            if not key or key == ":":
                continue
            by_key[key] = row
            sample_id = str(row.get("sample_id") or "").strip()
            sid = str(row.get("SID") or "").strip()
            if sample_id:
                by_id[sample_id].append(row)
            if sid:
                by_sid[sid].append(row)
            doi = str(row.get("DOI") or "").strip().casefold()
            if doi:
                by_doi[doi].append(row)
            composition = self._normalize_composition(row.get("composition"))
            if composition:
                by_composition[composition].append(row)
            sample_name = str(row.get("sample_name") or "").strip().casefold()
            if sample_name:
                by_name[sample_name].append(row)
        self._papers = papers
        self._samples_by_key = by_key
        self._samples_by_id = dict(by_id)
        self._samples_by_sid = dict(by_sid)
        self._samples_by_doi = dict(by_doi)
        self._samples_by_composition = dict(by_composition)
        self._samples_by_name = dict(by_name)

    def _resolve_samples(self, identifier: str) -> tuple[list[dict[str, str]], list[str]]:
        self._load_reference_tables()
        text = str(identifier or "").strip()
        if text.lower().startswith("starrydata2:"):
            text = text.split(":", 1)[1]
        assert self._samples_by_key is not None
        assert self._samples_by_id is not None
        assert self._samples_by_sid is not None
        assert self._samples_by_doi is not None
        assert self._samples_by_composition is not None
        assert self._samples_by_name is not None
        lowered = text.casefold()
        if lowered.startswith("doi:"):
            matches = self._samples_by_doi.get(lowered[4:].strip(), [])
            return matches, [] if matches else []
        if lowered.startswith(("sid:", "paper:")):
            sid = text.split(":", 1)[1].strip()
            matches = self._samples_by_sid.get(sid, [])
            return matches, [] if matches else []
        if text in self._samples_by_key:
            return [self._samples_by_key[text]], []
        warnings: list[str] = []
        if text.isdigit():
            by_id = self._samples_by_id.get(text, [])
            if by_id:
                if len(by_id) > 1:
                    warnings.append("sample_id_reused_across_starrydata2_papers")
                return by_id, warnings
        by_doi = self._samples_by_doi.get(lowered, [])
        if by_doi:
            return by_doi, []
        by_sid = self._samples_by_sid.get(text, [])
        if by_sid:
            return by_sid, []
        by_composition = self._samples_by_composition.get(
            self._normalize_composition(text), []
        )
        if by_composition:
            return by_composition, warnings
        by_name = self._samples_by_name.get(text.casefold(), [])
        if by_name:
            return by_name, warnings
        return [], []

    def _provenance(self) -> dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "source_path": relative_project_path(self.curves_path, self.project_root),
            "samples_path": relative_project_path(self.samples_path, self.project_root),
            "papers_path": relative_project_path(self.papers_path, self.project_root),
            "staging_manifest_path": (
                relative_project_path(self.manifest_path, self.project_root)
                if self.manifest_path.is_file()
                else None
            ),
            "registry_status": self.registry_record.get("registry_status"),
            "service_exposure_allowed": self.registry_record.get(
                "service_exposure_allowed"
            ) is True,
        }

    @staticmethod
    def _parse_sample_info(raw: Any) -> tuple[dict[str, Any] | None, str | None]:
        if raw is None or str(raw).strip() == "":
            return None, None
        try:
            parsed = json.loads(str(raw))
        except json.JSONDecodeError as exc:
            return None, f"sample_info_json_error:{exc.msg}"
        return (parsed, None) if isinstance(parsed, dict) else (None, "sample_info_not_object")

    def _paper_record(self, sid: str) -> dict[str, Any] | None:
        self._load_reference_tables()
        assert self._papers is not None
        row = self._papers.get(sid)
        if row is None:
            return None
        return {
            "SID": sid,
            "DOI": row.get("DOI"),
            "title": row.get("title"),
            "container_title": row.get("container_title"),
            "issued": row.get("issued"),
        }

    def _sample_details(self, row: Mapping[str, Any]) -> tuple[dict[str, Any], list[str]]:
        parsed, parse_error = self._parse_sample_info(row.get("sample_info"))
        warnings = [parse_error] if parse_error else []
        details = {
            "SID": row.get("SID"),
            "sample_id": row.get("sample_id"),
            "sample_name": row.get("sample_name"),
            "formula": row.get("composition"),
            "composition_details": row.get("composition_details"),
            "DOI": row.get("DOI"),
            "sample_info_raw": row.get("sample_info"),
        }
        return details, warnings

    def _material_record(
        self,
        sample: Mapping[str, Any],
        *,
        trace_id: str,
    ) -> dict[str, Any]:
        details, parse_warnings = self._sample_details(sample)
        sample_info, _ = self._parse_sample_info(sample.get("sample_info"))
        sid = str(sample.get("SID") or "").strip()
        return make_record(
            material_id=self._sample_key(sample),
            source=self.dataset_id,
            source_version=self.source_version,
            property_name=None,
            value=None,
            unit=None,
            structure=None,
            calculation_method="experimental_measurement",
            experimental_conditions=sample_info,
            provenance=self._provenance(),
            warnings=(
                "composition_is_source_token_not_stoichiometric_formula",
                "material_identity_is_paper_sample_scoped",
                *parse_warnings,
            ),
            trace_id=trace_id,
            details={
                **details,
                "paper": self._paper_record(sid),
            },
        )

    def query_material(
        self,
        identifier: str,
        *,
        trace_id: str,
        limit: int = 20,
    ) -> AdapterResult:
        limit = ensure_limit(limit, maximum=self.max_limit)
        samples, warnings = self._resolve_samples(identifier)
        selected = sorted(samples, key=self._sample_key)[:limit]
        if len(samples) > limit:
            warnings.append("material_result_truncated")
        records = [self._material_record(row, trace_id=trace_id) for row in selected]
        return AdapterResult(
            records=records,
            warnings=warnings if records else [
                *warnings,
                "material_not_found_in_starrydata2",
            ],
            status="ok" if records else "not_found",
            metadata={
                "total_matched_samples": len(samples),
                "returned_samples": len(selected),
            },
        )

    def get_material_properties(
        self,
        material_id: str,
        *,
        trace_id: str,
        properties: Iterable[str] | None = None,
    ) -> AdapterResult:
        del material_id, trace_id, properties
        return AdapterResult(
            records=[],
            warnings=["scalar_properties_not_supported_by_starrydata2_adapter"],
            status="unsupported",
        )

    def get_crystal_structure(
        self,
        material_id: str,
        *,
        trace_id: str,
    ) -> AdapterResult:
        del material_id, trace_id
        return AdapterResult(
            records=[],
            warnings=["structural_data_not_supported_by_starrydata2_adapter"],
            status="unsupported",
        )

    @staticmethod
    def _parse_curve_array(raw: Any) -> tuple[list[Any] | None, str | None]:
        try:
            value = json.loads(str(raw)) if isinstance(raw, str) else raw
        except json.JSONDecodeError as exc:
            return None, f"curve_array_json_error:{exc.msg}"
        if not isinstance(value, list):
            return None, "curve_array_not_list"
        return value, None

    def _curve_record(
        self,
        row: Mapping[str, Any],
        *,
        trace_id: str,
    ) -> tuple[dict[str, Any], list[str]]:
        sid = str(row.get("SID") or "").strip()
        sample_key = self._sample_key(row)
        x_values, x_error = self._parse_curve_array(row.get("x"))
        y_values, y_error = self._parse_curve_array(row.get("y"))
        warnings = [item for item in (x_error, y_error) if item]
        if x_values is not None and y_values is not None and len(x_values) != len(y_values):
            warnings.append("curve_axis_length_mismatch")
        point_count = min(len(x_values or []), len(y_values or []))
        if point_count < 2:
            warnings.append("curve_has_fewer_than_two_points")
        assert self._samples_by_key is not None
        sample = self._samples_by_key.get(sample_key)
        sample_info = None
        sample_details: dict[str, Any] = {}
        if sample is not None:
            sample_details, sample_warnings = self._sample_details(sample)
            warnings.extend(sample_warnings)
            sample_info, _ = self._parse_sample_info(sample.get("sample_info"))
        else:
            warnings.append("sample_metadata_missing_for_curve")
        raw_digest_source = json.dumps(
            dict(row),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        short_digest = hashlib.sha256(raw_digest_source).hexdigest()[:12]
        curve_id = f"starrydata2:{sample_key}:{row.get('figure_id') or 'figure'}:{short_digest}"
        prop_x = str(row.get("prop_x") or "")
        prop_y = str(row.get("prop_y") or "")
        property_label = prop_y or prop_x or "experimental_curve"
        paper = self._paper_record(sid)
        if paper is None:
            warnings.append("paper_metadata_missing_for_curve")
        record = make_record(
            material_id=sample_key,
            source=self.dataset_id,
            source_version=self.source_version,
            property_name=property_label,
            value=None,
            unit=str(row.get("unit_y") or "") or None,
            structure=None,
            calculation_method="experimental_measurement",
            experimental_conditions=sample_info,
            provenance=self._provenance(),
            warnings=warnings,
            trace_id=trace_id,
            details={
                "curve_id": curve_id,
                "axes": {
                    "x": {
                        "name": prop_x,
                        "unit": row.get("unit_x"),
                        "values": x_values,
                    },
                    "y": {
                        "name": prop_y,
                        "unit": row.get("unit_y"),
                        "values": y_values,
                    },
                },
                "point_count": point_count,
                "figure": {
                    "figure_id": row.get("figure_id"),
                    "figure_name": row.get("figure_name"),
                },
                "sample": sample_details or {
                    "SID": row.get("SID"),
                    "sample_id": row.get("sample_id"),
                    "formula": row.get("composition"),
                    "DOI": row.get("DOI"),
                },
                "paper": paper,
                "source_row": {
                    "SID": row.get("SID"),
                    "sample_id": row.get("sample_id"),
                    "DOI": row.get("DOI"),
                    "composition": row.get("composition"),
                },
            },
        )
        return record, warnings

    @staticmethod
    def _property_matches(row: Mapping[str, Any], property_filter: str | None) -> bool:
        if not property_filter:
            return True
        needle = property_filter.casefold()
        fields = (
            str(row.get("prop_y") or ""),
            str(row.get("prop_x") or ""),
            f"{row.get('prop_y') or ''} / {row.get('prop_x') or ''}",
        )
        return any(needle in value.casefold() for value in fields)

    def query_experimental_curves(
        self,
        material: str,
        *,
        trace_id: str,
        property_filter: str | None = None,
        limit: int = 20,
    ) -> AdapterResult:
        limit = ensure_limit(limit, maximum=self.max_limit)
        text = str(material or "").strip()
        if not text:
            raise MaterialsDataError("invalid_material_query", "material identifier is empty")
        samples, warnings = self._resolve_samples(text)
        if not samples:
            return AdapterResult(
                records=[],
                warnings=["material_not_found_in_starrydata2"],
                status="not_found",
            )
        allowed_keys = {self._sample_key(row) for row in samples}
        total_matched = 0
        records: list[dict[str, Any]] = []
        for row in self._iter_gzip_csv(self.curves_path):
            if self._sample_key(row) not in allowed_keys:
                continue
            if not self._property_matches(row, property_filter):
                continue
            total_matched += 1
            if len(records) >= limit:
                continue
            record, item_warnings = self._curve_record(row, trace_id=trace_id)
            records.append(record)
            warnings.extend(item_warnings)
        if total_matched > limit:
            warnings.append("experimental_curve_result_truncated")
        return AdapterResult(
            records=records,
            warnings=warnings if records else [
                *warnings,
                "experimental_curve_not_found",
            ],
            status="ok" if records else "not_found",
            metadata={
                "total_matched_curves": total_matched,
                "returned_curves": len(records),
            },
        )
