"""Unified, fail-closed query facade for audited local materials datasets."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from materials_data_service.access import (
    ExternalSourceAccessPolicy,
    SourceAccessDecision,
)
from materials_data_service.adapters.jarvis import JarvisAdapter
from materials_data_service.adapters.materials_project import MaterialsProjectAdapter
from materials_data_service.adapters.starrydata2 import Starrydata2Adapter
from materials_data_service.contracts import (
    AdapterResult,
    DEFAULT_DERIVED_REL,
    DEFAULT_REGISTRY_REL,
    PRODUCTION_ACCESS_MODE,
    MaterialsDataError,
    ensure_limit,
    make_response,
    normalize_sources,
    normalize_trace_id,
    relative_project_path,
)
from materials_data_service.entity_alignment import (
    align_material_candidates,
    candidate_from_source_record,
)
from materials_data_service.unit_comparison import assess_property_comparability


DEFAULT_MP_SUMMARY_REL = (
    "data/external/raw/materials_project/expanded_20261225/summary/summary.jsonl"
)
DEFAULT_JARVIS_ARCHIVE_REL = (
    "data/external/raw/jarvis/energy_20261225/jdft_3d-12-12-2022.json.zip"
)
DEFAULT_STARRY_STAGING_REL = (
    "data/external/staging/stage9_2_2/starrydata2/data-20261224/BatteryMaterials"
)
_DEFAULT_SOURCE_ORDER = ("materials_project", "jarvis", "starrydata2")


class MaterialsDataService:
    """Query local audited datasets through one stable contract.

    Production access is the default and is denied unless the shared external
    dataset registry explicitly approves both license and service exposure.
    Callers may opt into ``local_audit`` for explicitly isolated local checks;
    that mode always emits access-boundary warnings.
    """

    def __init__(
        self,
        *,
        project_root: str | Path | None = None,
        access_mode: str = PRODUCTION_ACCESS_MODE,
        registry_path: str | Path | None = None,
        materials_project_summary_path: str | Path | None = None,
        jarvis_archive_path: str | Path | None = None,
        starrydata2_staging_dir: str | Path | None = None,
        derived_dir: str | Path | None = None,
        use_index_cache: bool = True,
    ):
        self.project_root = (
            Path(project_root).expanduser().resolve()
            if project_root is not None
            else Path(__file__).resolve().parents[1]
        )
        self.access_mode = access_mode
        self.registry_path = (
            Path(registry_path).expanduser().resolve()
            if registry_path is not None
            else self.project_root / DEFAULT_REGISTRY_REL
        )
        self.materials_project_summary_path = (
            Path(materials_project_summary_path).expanduser().resolve()
            if materials_project_summary_path is not None
            else self.project_root / DEFAULT_MP_SUMMARY_REL
        )
        self.jarvis_archive_path = (
            Path(jarvis_archive_path).expanduser().resolve()
            if jarvis_archive_path is not None
            else self.project_root / DEFAULT_JARVIS_ARCHIVE_REL
        )
        self.starrydata2_staging_dir = (
            Path(starrydata2_staging_dir).expanduser().resolve()
            if starrydata2_staging_dir is not None
            else self.project_root / DEFAULT_STARRY_STAGING_REL
        )
        self.derived_dir = (
            Path(derived_dir).expanduser().resolve()
            if derived_dir is not None
            else self.project_root / DEFAULT_DERIVED_REL
        )
        self.use_index_cache = bool(use_index_cache)
        self.policy = ExternalSourceAccessPolicy(
            registry_path=self.registry_path,
            project_root=self.project_root,
            access_mode=access_mode,
        )
        self._adapters: dict[str, Any] = {}

    def _default_sources(self) -> list[str]:
        return list(_DEFAULT_SOURCE_ORDER)

    @staticmethod
    def _infer_sources(identifier: str) -> list[str]:
        text = str(identifier or "").strip()
        lowered = text.lower()
        if lowered.startswith("mp-"):
            return ["materials_project"]
        if lowered.startswith("jvasp-"):
            return ["jarvis"]
        if lowered.startswith("starrydata2:") or (
            ":" in text and all(part.strip().isdigit() for part in text.split(":", 1))
        ):
            return ["starrydata2"]
        return list(_DEFAULT_SOURCE_ORDER)

    @staticmethod
    def _selected_sources(
        identifier: str,
        sources: Iterable[str] | str | None,
    ) -> list[str]:
        requested = normalize_sources(sources)
        return requested or MaterialsDataService._infer_sources(identifier)

    def source_access(self, source: str | None = None) -> dict[str, Any]:
        selected = (
            [str(source)]
            if source is not None
            else self._default_sources()
        )
        decisions: list[dict[str, Any]] = []
        for dataset_id in selected:
            decision = self.policy.decide(dataset_id)
            decisions.append(self._decision_payload(decision))
        return {
            "access_mode": self.access_mode,
            "production_exposure": False,
            "registry_path": relative_project_path(self.registry_path, self.project_root),
            "registry_digest": self.policy.registry_digest,
            "sources": decisions,
        }

    @staticmethod
    def _decision_payload(decision: SourceAccessDecision) -> dict[str, Any]:
        record = decision.registry_record
        return {
            "dataset_id": decision.dataset_id,
            "allowed": decision.allowed,
            "reason": decision.reason,
            "license_status": record.get("license_status"),
            "license_verified": record.get("license_verified"),
            "service_exposure_allowed": record.get("service_exposure_allowed") is True,
            "warnings": list(decision.warnings),
        }

    def _adapter(self, source: str, decision: SourceAccessDecision) -> Any:
        existing = self._adapters.get(source)
        if existing is not None:
            return existing
        if source == "materials_project":
            index_path = (
                self.derived_dir / "materials_project_summary_index.sqlite"
                if self.use_index_cache
                else None
            )
            adapter: Any = MaterialsProjectAdapter(
                raw_path=self.materials_project_summary_path,
                project_root=self.project_root,
                registry_record=decision.registry_record,
                index_path=index_path,
            )
        elif source == "jarvis":
            index_path = (
                self.derived_dir / "jarvis_jdft3d_record_cache.sqlite"
                if self.use_index_cache
                else None
            )
            adapter = JarvisAdapter(
                raw_path=self.jarvis_archive_path,
                project_root=self.project_root,
                registry_record=decision.registry_record,
                index_path=index_path,
            )
        elif source == "starrydata2":
            adapter = Starrydata2Adapter(
                staging_dir=self.starrydata2_staging_dir,
                project_root=self.project_root,
                registry_record=decision.registry_record,
            )
        else:
            raise MaterialsDataError("unsupported_source", f"unsupported source: {source}")
        self._adapters[source] = adapter
        return adapter

    def _base_provenance(
        self,
        *,
        decisions: list[SourceAccessDecision],
    ) -> dict[str, Any]:
        return {
            "data_service_schema": "mat-ai/materials-data-service/v1",
            "registry_path": relative_project_path(self.registry_path, self.project_root),
            "registry_digest": self.policy.registry_digest,
            "source_access": [self._decision_payload(item) for item in decisions],
            "external_data_exposed_as_production": False,
        }

    def _blocked_response(
        self,
        *,
        trace_id: str,
        query: Mapping[str, Any],
        decisions: list[SourceAccessDecision],
    ) -> dict[str, Any]:
        warnings = ["access_blocked"]
        for decision in decisions:
            warnings.extend(
                f"{decision.dataset_id}:{item}" for item in decision.warnings
            )
            if decision.reason:
                warnings.append(f"{decision.dataset_id}:{decision.reason}")
        return make_response(
            ok=False,
            status="blocked_by_access_policy",
            access_mode=self.access_mode,
            trace_id=trace_id,
            query=query,
            records=[],
            warnings=warnings,
            provenance={
                **self._base_provenance(decisions=decisions),
                "access_blocked": True,
            },
        )

    def _adapter_results_response(
        self,
        *,
        trace_id: str,
        query: Mapping[str, Any],
        decisions: list[SourceAccessDecision],
        results: list[tuple[str, AdapterResult]],
    ) -> dict[str, Any]:
        records: list[dict[str, Any]] = []
        warnings: list[str] = []
        source_status: dict[str, str] = {}
        metadata: dict[str, Any] = {"sources": {}}
        for source, result in results:
            source_status[source] = result.status
            records.extend(result.records)
            warnings.extend(f"{source}:{item}" for item in result.warnings)
            metadata["sources"][source] = {
                "status": result.status,
                "record_count": len(result.records),
                **(result.metadata or {}),
            }
        for decision in decisions:
            prefix = f"{decision.dataset_id}:"
            if not decision.allowed:
                warnings.append(f"{prefix}{decision.reason}")
            warnings.extend(f"{prefix}{item}" for item in decision.warnings)
        blocked_count = sum(not item.allowed for item in decisions)
        if records:
            status = "ok"
            ok = True
        elif blocked_count == len(decisions):
            status = "blocked_by_access_policy"
            ok = False
        elif any(item.status == "not_found" for _, item in results) and any(
            item.status == "ok" for _, item in results
        ):
            status = "not_found"
            ok = True
        elif results and all(item.status == "unsupported" for _, item in results):
            status = "unsupported"
            ok = True
        else:
            status = "not_found"
            ok = True
        metadata["source_status"] = source_status
        return make_response(
            ok=ok,
            status=status,
            access_mode=self.access_mode,
            trace_id=trace_id,
            query=query,
            records=records,
            warnings=warnings,
            provenance={
                **self._base_provenance(decisions=decisions),
                "source_record_counts": {
                    source: len(result.records) for source, result in results
                },
            },
            metadata=metadata,
        )

    def _authorize_sources(
        self,
        sources: list[str],
    ) -> tuple[list[tuple[str, SourceAccessDecision]], list[SourceAccessDecision]]:
        allowed: list[tuple[str, SourceAccessDecision]] = []
        decisions: list[SourceAccessDecision] = []
        for source in sources:
            decision = self.policy.decide(source)
            decisions.append(decision)
            if decision.allowed:
                allowed.append((source, decision))
        return allowed, decisions

    @staticmethod
    def _is_explicit_source_id(source: str, identifier: str) -> bool:
        text = str(identifier or "").strip().casefold()
        if source == "materials_project":
            return text.startswith("mp-")
        if source == "jarvis":
            return text.startswith("jvasp-")
        if source == "starrydata2":
            return ":" in text or text.startswith("starrydata2:")
        return False

    @staticmethod
    def _candidate_identity(record: Mapping[str, Any]) -> dict[str, Any]:
        details = record.get("details")
        details = details if isinstance(details, Mapping) else {}
        identity = details.get("identity")
        if isinstance(identity, Mapping):
            return dict(identity)
        identity = details.get("identity_resolution")
        return dict(identity) if isinstance(identity, Mapping) else {}

    def _enrich_resolved_record(
        self,
        record: Mapping[str, Any],
        candidate_record: Mapping[str, Any],
        *,
        query_identifier: str,
    ) -> dict[str, Any]:
        payload = dict(record)
        details = dict(record.get("details") or {}) if isinstance(record.get("details"), Mapping) else {}
        identity = self._candidate_identity(candidate_record)
        identity.update({
            "query_identifier": query_identifier,
            "resolved_material_id": candidate_record.get("material_id"),
            "resolved_from_formula": True,
            "identity_scope": "source_scoped_material_entry",
        })
        details["identity_resolution"] = identity
        details["formula_query_resolution"] = {
            "query_identifier": query_identifier,
            "source_candidate_id": candidate_record.get("material_id"),
            "source_scoped": True,
        }
        payload["details"] = details
        return payload

    def _resolved_property_records_by_formula(
        self,
        adapter: Any,
        source: str,
        identifier: str,
        *,
        properties: list[str] | None,
        trace_id: str,
        limit: int,
    ) -> AdapterResult:
        resolved = adapter.query_material(identifier, trace_id=trace_id, limit=limit)
        if not resolved.records:
            return resolved
        candidates = list(resolved.records)
        records: list[dict[str, Any]] = []
        warnings = list(resolved.warnings)
        candidate_ids = [str(item.get("material_id") or "") for item in candidates]
        unsupported_count = 0
        for candidate in candidates:
            material_id = str(candidate.get("material_id") or "")
            if not material_id:
                continue
            result = adapter.get_material_properties(
                material_id,
                trace_id=trace_id,
                properties=properties,
            )
            if result.status == "unsupported":
                unsupported_count += 1
            warnings.extend(f"{material_id}:{item}" for item in result.warnings)
            for record in result.records:
                records.append(self._enrich_resolved_record(
                    record,
                    candidate,
                    query_identifier=identifier,
                ))
            if not result.records and result.status not in {"ok", "unsupported"}:
                warnings.append(f"{material_id}:{result.status}")
        if len(candidates) > 1:
            warnings.extend([
                "formula_resolved_to_multiple_source_candidates",
                "multiple_polymorphs_or_candidates_require_review",
            ])
        warnings.append("formula_resolution_is_source_scoped_not_global_identity")
        if len(candidates) >= limit:
            warnings.append("formula_candidate_result_limit_reached")
        if records:
            status = "ok"
        elif candidates and unsupported_count == len(candidates):
            status = "unsupported"
        else:
            status = "not_found"
        return AdapterResult(
            records=records,
            warnings=list(dict.fromkeys(warnings)),
            status=status,
            metadata={
                "resolved_from_formula": True,
                "source": source,
                "candidate_query_limit": limit,
                "candidate_count": len(candidates),
                "candidate_material_ids": candidate_ids,
                "multi_candidate_result": len(candidates) > 1,
            },
        )

    def _resolved_structure_records_by_formula(
        self,
        adapter: Any,
        source: str,
        identifier: str,
        *,
        trace_id: str,
        limit: int,
    ) -> AdapterResult:
        resolved = adapter.query_material(identifier, trace_id=trace_id, limit=limit)
        if not resolved.records:
            return resolved
        candidates = list(resolved.records)
        records: list[dict[str, Any]] = []
        warnings = list(resolved.warnings)
        candidate_ids = [str(item.get("material_id") or "") for item in candidates]
        for candidate in candidates:
            material_id = str(candidate.get("material_id") or "")
            if not material_id:
                continue
            result = adapter.get_crystal_structure(material_id, trace_id=trace_id)
            warnings.extend(f"{material_id}:{item}" for item in result.warnings)
            for record in result.records:
                records.append(self._enrich_resolved_record(
                    record,
                    candidate,
                    query_identifier=identifier,
                ))
        if len(candidates) > 1:
            warnings.extend([
                "formula_resolved_to_multiple_source_candidates",
                "multiple_polymorphs_or_candidates_require_review",
            ])
        warnings.append("formula_resolution_is_source_scoped_not_global_identity")
        if len(candidates) >= limit:
            warnings.append("formula_candidate_result_limit_reached")
        return AdapterResult(
            records=records,
            warnings=list(dict.fromkeys(warnings)),
            status="ok" if records else "not_found",
            metadata={
                "resolved_from_formula": True,
                "source": source,
                "candidate_query_limit": limit,
                "candidate_count": len(candidates),
                "candidate_material_ids": candidate_ids,
                "multi_candidate_result": len(candidates) > 1,
            },
        )

    def query_material(
        self,
        identifier: str,
        *,
        sources: Iterable[str] | str | None = None,
        limit: int = 20,
        trace_id: str | None = None,
    ) -> dict[str, Any]:
        trace = normalize_trace_id(trace_id)
        limit = ensure_limit(limit)
        text = str(identifier or "").strip()
        if not text:
            raise MaterialsDataError("invalid_material_query", "material identifier is empty")
        selected = self._selected_sources(text, sources)
        allowed, decisions = self._authorize_sources(selected)
        query = {
            "operation": "query_material",
            "identifier": text,
            "sources": selected,
            "limit": limit,
        }
        if not allowed:
            return self._blocked_response(
                trace_id=trace,
                query=query,
                decisions=decisions,
            )
        results: list[tuple[str, AdapterResult]] = []
        for source, decision in allowed:
            adapter = self._adapter(source, decision)
            results.append((
                source,
                adapter.query_material(text, trace_id=trace, limit=limit),
            ))
        return self._adapter_results_response(
            trace_id=trace,
            query=query,
            decisions=decisions,
            results=results,
        )

    def get_material_properties(
        self,
        material_id: str,
        *,
        properties: Iterable[str] | str | None = None,
        sources: Iterable[str] | str | None = None,
        limit: int = 10,
        trace_id: str | None = None,
    ) -> dict[str, Any]:
        trace = normalize_trace_id(trace_id)
        limit = ensure_limit(limit, maximum=50)
        text = str(material_id or "").strip()
        if not text:
            raise MaterialsDataError("invalid_material_query", "material identifier is empty")
        if isinstance(properties, str):
            property_names = [properties]
        elif properties is None:
            property_names = None
        else:
            property_names = [str(item).strip() for item in properties if str(item).strip()]
            if not property_names:
                raise MaterialsDataError("invalid_property_query", "properties is empty")
        selected = self._selected_sources(text, sources)
        allowed, decisions = self._authorize_sources(selected)
        query = {
            "operation": "get_material_properties",
            "material_id": text,
            "properties": property_names,
            "sources": selected,
            "candidate_limit": limit,
        }
        if not allowed:
            return self._blocked_response(
                trace_id=trace,
                query=query,
                decisions=decisions,
            )
        results: list[tuple[str, AdapterResult]] = []
        for source, decision in allowed:
            adapter = self._adapter(source, decision)
            if (
                source in {"materials_project", "jarvis"}
                and not self._is_explicit_source_id(source, text)
            ):
                result = self._resolved_property_records_by_formula(
                    adapter,
                    source,
                    text,
                    properties=property_names,
                    trace_id=trace,
                    limit=limit,
                )
            else:
                result = adapter.get_material_properties(
                    text,
                    trace_id=trace,
                    properties=property_names,
                )
            results.append((
                source,
                result,
            ))
        return self._adapter_results_response(
            trace_id=trace,
            query=query,
            decisions=decisions,
            results=results,
        )

    def get_crystal_structure(
        self,
        material_id: str,
        *,
        source: str | None = None,
        limit: int = 20,
        trace_id: str | None = None,
    ) -> dict[str, Any]:
        trace = normalize_trace_id(trace_id)
        limit = ensure_limit(limit, maximum=50)
        text = str(material_id or "").strip()
        if not text:
            raise MaterialsDataError("invalid_material_query", "material identifier is empty")
        selected = self._selected_sources(text, source)
        allowed, decisions = self._authorize_sources(selected)
        query = {
            "operation": "get_crystal_structure",
            "material_id": text,
            "sources": selected,
            "candidate_limit": limit,
        }
        if not allowed:
            return self._blocked_response(
                trace_id=trace,
                query=query,
                decisions=decisions,
            )
        results: list[tuple[str, AdapterResult]] = []
        for source_id, decision in allowed:
            adapter = self._adapter(source_id, decision)
            if (
                source_id in {"materials_project", "jarvis"}
                and not self._is_explicit_source_id(source_id, text)
            ):
                result = self._resolved_structure_records_by_formula(
                    adapter,
                    source_id,
                    text,
                    trace_id=trace,
                    limit=limit,
                )
            else:
                result = adapter.get_crystal_structure(text, trace_id=trace)
            results.append((
                source_id,
                result,
            ))
        return self._adapter_results_response(
            trace_id=trace,
            query=query,
            decisions=decisions,
            results=results,
        )

    def query_experimental_curves(
        self,
        material: str,
        *,
        property: str | None = None,
        source: str = "starrydata2",
        limit: int = 20,
        trace_id: str | None = None,
    ) -> dict[str, Any]:
        trace = normalize_trace_id(trace_id)
        limit = ensure_limit(limit)
        text = str(material or "").strip()
        if not text:
            raise MaterialsDataError("invalid_material_query", "material identifier is empty")
        selected = [str(source)]
        allowed, decisions = self._authorize_sources(selected)
        query = {
            "operation": "query_experimental_curves",
            "material": text,
            "property": property,
            "sources": selected,
            "limit": limit,
        }
        if not allowed:
            return self._blocked_response(
                trace_id=trace,
                query=query,
                decisions=decisions,
            )
        source_id, decision = allowed[0]
        if source_id != "starrydata2":
            result = AdapterResult(
                records=[],
                warnings=["experimental_curves_only_supported_by_starrydata2"],
                status="unsupported",
            )
        else:
            adapter = self._adapter(source_id, decision)
            result = adapter.query_experimental_curves(
                text,
                trace_id=trace,
                property_filter=property,
                limit=limit,
            )
        return self._adapter_results_response(
            trace_id=trace,
            query=query,
            decisions=decisions,
            results=[(source_id, result)],
        )

    @staticmethod
    def _numeric_value(record: Mapping[str, Any]) -> float | None:
        value = record.get("value")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        return float(value)

    def compare_computed_and_experimental(
        self,
        computed_material_id: str,
        experimental_material: str,
        property_name: str,
        *,
        computed_source: str = "materials_project",
        experimental_source: str = "starrydata2",
        experimental_property: str | None = None,
        limit: int = 20,
        trace_id: str | None = None,
    ) -> dict[str, Any]:
        trace = normalize_trace_id(trace_id)
        limit = ensure_limit(limit)
        property_text = str(property_name or "").strip()
        if not property_text:
            raise MaterialsDataError("invalid_property_query", "property_name is empty")
        computed = self.get_material_properties(
            computed_material_id,
            properties=[property_text],
            sources=[computed_source],
            limit=min(limit, 50),
            trace_id=trace,
        )
        experimental = self.query_experimental_curves(
            experimental_material,
            property=experimental_property,
            source=experimental_source,
            limit=limit,
            trace_id=trace,
        )
        query = {
            "operation": "compare_computed_and_experimental",
            "computed_material_id": computed_material_id,
            "computed_source": computed_source,
            "experimental_material": experimental_material,
            "experimental_source": experimental_source,
            "property": property_text,
            "experimental_property": experimental_property,
            "limit": limit,
        }
        decisions = [
            self.policy.decide(computed_source),
            self.policy.decide(experimental_source),
        ]
        computed_records = list(computed.get("records", []))
        experimental_records = list(experimental.get("records", []))
        records = [*computed_records, *experimental_records]
        warnings = [
            *computed.get("warnings", []),
            *experimental.get("warnings", []),
            "cross_source_material_identity_was_caller_supplied",
        ]
        identity_assessment = align_material_candidates(records)
        matched_identity = any(
            int(cluster.get("member_count") or 0) > 1
            for cluster in identity_assessment.get("clusters", [])
        )
        if not matched_identity:
            warnings.append("cross_source_material_identity_not_verified")
        if (
            not computed.get("ok")
            or not experimental.get("ok")
            or not computed_records
            or not experimental_records
        ):
            blocked = any(not item.allowed for item in decisions)
            status = "blocked_by_access_policy" if blocked else "not_found"
            return make_response(
                ok=not blocked,
                status=status,
                access_mode=self.access_mode,
                trace_id=trace,
                query=query,
                records=records,
                warnings=warnings,
                provenance=self._base_provenance(decisions=decisions),
                metadata={
                    "computed": computed.get("metadata", {}),
                    "experimental": experimental.get("metadata", {}),
                    "identity_alignment": identity_assessment,
                    "comparison": {
                        "comparable": False,
                        "reason": status,
                    },
                },
            )

        scalar_computed = [
            record for record in computed_records
            if self._numeric_value(record) is not None
        ]
        scalar_experimental = [
            record for record in experimental_records
            if self._numeric_value(record) is not None
            and not (record.get("details") or {}).get("axes")
        ]
        curve_experimental = [
            record for record in experimental_records
            if (record.get("details") or {}).get("axes")
        ]
        candidate_comparisons: list[dict[str, Any]] = []
        for computed_record in scalar_computed:
            for experimental_record in scalar_experimental:
                assessment = assess_property_comparability(
                    computed_record,
                    experimental_record,
                )
                candidate_comparisons.append({
                    "computed_record_index": computed_records.index(computed_record),
                    "experimental_record_index": len(computed_records) + experimental_records.index(experimental_record),
                    "comparison_status": assessment["status"],
                    "comparable": bool(assessment["comparable"] and matched_identity),
                    "assessment": assessment,
                })
                warnings.extend(assessment.get("warnings", []))

        if candidate_comparisons:
            comparable_count = sum(
                item["comparable"] is True for item in candidate_comparisons
            )
            all_assessments_comparable = comparable_count == len(candidate_comparisons)
            reasons: list[str] = []
            if not matched_identity:
                reasons.append("material_entity_identity_not_verified")
            for item in candidate_comparisons:
                reasons.extend(item["assessment"].get("reasons", []))
            reason = reasons[0] if reasons else (
                "compatible_units_property_and_method"
                if all_assessments_comparable
                else "comparison_requires_review"
            )
            status = "ok" if all_assessments_comparable and matched_identity else "needs_review"
            comparison_summary: dict[str, Any] = {
                "comparable": all_assessments_comparable and matched_identity,
                "count": len(candidate_comparisons),
                "comparisons": [
                    {
                        "computed_record_index": item["computed_record_index"],
                        "experimental_record_index": item["experimental_record_index"],
                        "computed_value": item["assessment"]["quantity_comparison"]["left"]["value"],
                        "experimental_value": item["assessment"]["quantity_comparison"]["right"]["value"],
                        "computed_unit": item["assessment"]["quantity_comparison"]["left"]["unit"]["raw"],
                        "experimental_unit": item["assessment"]["quantity_comparison"]["right"]["unit"]["raw"],
                        "canonical_unit": item["assessment"]["quantity_comparison"]["canonical_unit"],
                        "computed_canonical_value": item["assessment"]["quantity_comparison"]["left_canonical_value"],
                        "experimental_canonical_value": item["assessment"]["quantity_comparison"]["right_canonical_value"],
                        "delta_experimental_minus_computed": item["assessment"]["quantity_comparison"]["delta_right_minus_left"],
                        "status": item["assessment"]["status"],
                        "comparable": item["comparable"],
                        "reasons": item["assessment"]["reasons"],
                    }
                    for item in candidate_comparisons
                ],
                "reason": reason,
                "reasons": list(dict.fromkeys(reasons)),
            }
            ok = True
        elif curve_experimental:
            status = "needs_review"
            comparison_summary = {
                "comparable": False,
                "reason": "experimental_records_are_curves_not_scalar_values",
                "required_next_step": "select_metric_definition_and_matching_units_before_comparison",
            }
            warnings.append("comparison_blocked_pending_metric_selection")
            ok = True
        else:
            status = "needs_review"
            comparison_summary = {
                "comparable": False,
                "reason": "missing_comparable_scalar_or_matching_units",
            }
            warnings.append("comparison_not_available_without_matching_units")
            ok = True
        return make_response(
            ok=ok,
            status=status,
            access_mode=self.access_mode,
            trace_id=trace,
            query=query,
            records=records,
            warnings=warnings,
            provenance=self._base_provenance(decisions=decisions),
            metadata={
                "computed_record_count": len(computed_records),
                "experimental_record_count": len(experimental_records),
                "identity_alignment": identity_assessment,
                "comparison": comparison_summary,
            },
        )

    def compare_computed_properties(
        self,
        material_id: str,
        property_name: str,
        *,
        right_property_name: str | None = None,
        left_source: str = "materials_project",
        right_source: str = "jarvis",
        limit: int = 10,
        trace_id: str | None = None,
    ) -> dict[str, Any]:
        """Compare two computed-source properties after entity and unit checks.

        The caller supplies a cross-source material identifier.  The service
        resolves source-scoped candidates separately and only compares records
        linked by the deterministic entity-alignment rules.  A formula-only
        match or a method mismatch remains ``needs_review``.
        """
        trace = normalize_trace_id(trace_id)
        limit = ensure_limit(limit, maximum=50)
        left_property = str(property_name or "").strip()
        right_property = str(right_property_name or property_name or "").strip()
        if not left_property or not right_property:
            raise MaterialsDataError("invalid_property_query", "property_name is empty")
        if left_source == right_source:
            raise MaterialsDataError(
                "invalid_comparison_sources",
                "left_source and right_source must be different sources",
            )
        left = self.get_material_properties(
            material_id,
            properties=[left_property],
            sources=[left_source],
            limit=limit,
            trace_id=trace,
        )
        right = self.get_material_properties(
            material_id,
            properties=[right_property],
            sources=[right_source],
            limit=limit,
            trace_id=trace,
        )
        decisions = [self.policy.decide(left_source), self.policy.decide(right_source)]
        left_records = list(left.get("records", []))
        right_records = list(right.get("records", []))
        records = [*left_records, *right_records]
        query = {
            "operation": "compare_computed_properties",
            "material_id": material_id,
            "left_source": left_source,
            "left_property": left_property,
            "right_source": right_source,
            "right_property": right_property,
            "limit": limit,
        }
        warnings = [*left.get("warnings", []), *right.get("warnings", [])]
        identity_alignment = align_material_candidates(records)
        if not left.get("ok") or not right.get("ok") or not left_records or not right_records:
            blocked = any(not item.allowed for item in decisions)
            status = "blocked_by_access_policy" if blocked else "not_found"
            return make_response(
                ok=not blocked,
                status=status,
                access_mode=self.access_mode,
                trace_id=trace,
                query=query,
                records=records,
                warnings=warnings,
                provenance=self._base_provenance(decisions=decisions),
                metadata={
                    "left": left.get("metadata", {}),
                    "right": right.get("metadata", {}),
                    "identity_alignment": identity_alignment,
                    "comparison": {"comparable": False, "reason": status},
                },
            )

        clusters = [
            cluster for cluster in identity_alignment.get("clusters", [])
            if int(cluster.get("member_count") or 0) > 1
        ]
        comparisons: list[dict[str, Any]] = []
        for cluster in clusters:
            member_ids = set(cluster.get("member_candidate_ids") or [])
            cluster_left = [
                (left_records.index(record), record)
                for record in left_records
                if f"{record.get('source')}:{record.get('material_id')}" in member_ids
            ]
            cluster_right = [
                (len(left_records) + right_records.index(record), record)
                for record in right_records
                if f"{record.get('source')}:{record.get('material_id')}" in member_ids
            ]
            for left_index, left_record in cluster_left:
                for right_index, right_record in cluster_right:
                    assessment = assess_property_comparability(left_record, right_record)
                    warnings.extend(assessment.get("warnings", []))
                    comparisons.append({
                        "cluster_id": cluster.get("cluster_id"),
                        "left_record_index": left_index,
                        "right_record_index": right_index,
                        "left_candidate_id": f"{left_record.get('source')}:{left_record.get('material_id')}",
                        "right_candidate_id": f"{right_record.get('source')}:{right_record.get('material_id')}",
                        "status": assessment["status"],
                        "comparable": assessment["comparable"],
                        "reasons": assessment["reasons"],
                        "method_equivalent": assessment["method_equivalent"],
                        "canonical_unit": assessment["quantity_comparison"]["canonical_unit"],
                        "left_value": assessment["quantity_comparison"]["left"]["value"],
                        "left_unit": assessment["quantity_comparison"]["left"]["unit"]["raw"],
                        "left_canonical_value": assessment["quantity_comparison"]["left_canonical_value"],
                        "right_value": assessment["quantity_comparison"]["right"]["value"],
                        "right_unit": assessment["quantity_comparison"]["right"]["unit"]["raw"],
                        "right_canonical_value": assessment["quantity_comparison"]["right_canonical_value"],
                        "delta_right_minus_left": assessment["quantity_comparison"]["delta_right_minus_left"],
                    })
        if not clusters:
            reason = "material_entity_identity_not_verified"
            status = "needs_review"
            warnings.append(reason)
        elif not comparisons:
            reason = "matched_entity_has_no_matching_property_records"
            status = "needs_review"
            warnings.append(reason)
        else:
            all_comparable = all(item["comparable"] for item in comparisons)
            reasons = list(dict.fromkeys(
                reason for item in comparisons for reason in item.get("reasons", [])
            ))
            if all_comparable:
                status = "ok"
                reason = "compatible_units_property_and_method"
            else:
                status = "needs_review"
                reason = reasons[0] if reasons else "comparison_requires_review"
        return make_response(
            ok=True,
            status=status,
            access_mode=self.access_mode,
            trace_id=trace,
            query=query,
            records=records,
            warnings=warnings,
            provenance=self._base_provenance(decisions=decisions),
            metadata={
                "left_record_count": len(left_records),
                "right_record_count": len(right_records),
                "identity_alignment": identity_alignment,
                "comparison": {
                    "comparable": status == "ok",
                    "reason": reason,
                    "count": len(comparisons),
                    "comparisons": comparisons,
                },
            },
        )
