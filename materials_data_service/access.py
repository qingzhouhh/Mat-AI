"""Registry-backed access decisions for external materials data sources."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from matcurvs_patch.data_governance.contracts import read_json
from materials_data_service.contracts import (
    LOCAL_AUDIT_ACCESS_MODE,
    PRODUCTION_ACCESS_MODE,
    VALID_ACCESS_MODES,
    MaterialsDataError,
    relative_project_path,
)


EXTERNAL_DATASET_REGISTRY_SCHEMA = "mat-ai/external-dataset-registry/v1"
SUPPORTED_SOURCE_IDS = frozenset({"materials_project", "jarvis", "starrydata2"})


@dataclass(frozen=True)
class SourceAccessDecision:
    dataset_id: str
    access_mode: str
    allowed: bool
    reason: str
    registry_record: dict[str, Any]
    warnings: tuple[str, ...]


class ExternalSourceAccessPolicy:
    """Apply fail-closed access rules without modifying the shared registry."""

    def __init__(
        self,
        *,
        registry_path: str | Path,
        project_root: str | Path,
        access_mode: str,
    ):
        if access_mode not in VALID_ACCESS_MODES:
            raise MaterialsDataError(
                "invalid_access_mode",
                f"access_mode must be one of {sorted(VALID_ACCESS_MODES)}",
            )
        path = Path(registry_path).expanduser().resolve()
        if not path.is_file():
            raise MaterialsDataError(
                "registry_missing",
                f"external dataset registry does not exist: {relative_project_path(path, project_root)}",
            )
        raw = read_json(path)
        if not isinstance(raw, Mapping):
            raise MaterialsDataError("registry_invalid", "registry root must be an object")
        if raw.get("schema_version") != EXTERNAL_DATASET_REGISTRY_SCHEMA:
            raise MaterialsDataError(
                "registry_invalid",
                "registry schema_version is not mat-ai/external-dataset-registry/v1",
            )
        records = raw.get("records")
        if not isinstance(records, list):
            raise MaterialsDataError("registry_invalid", "registry records must be a list")
        self._records = {
            str(item.get("dataset_id")): dict(item)
            for item in records
            if isinstance(item, Mapping) and item.get("dataset_id")
        }
        self.registry_path = path
        self.project_root = Path(project_root).expanduser().resolve()
        self.access_mode = access_mode
        self.registry_digest = raw.get("registry_digest")

    def decide(self, dataset_id: str) -> SourceAccessDecision:
        source = str(dataset_id or "").strip()
        record = self._records.get(source)
        if source not in SUPPORTED_SOURCE_IDS or record is None:
            return SourceAccessDecision(
                dataset_id=source,
                access_mode=self.access_mode,
                allowed=False,
                reason="unsupported_source",
                registry_record=record or {},
                warnings=("source_not_supported",),
            )

        warnings: list[str] = []
        if self.access_mode == PRODUCTION_ACCESS_MODE:
            service_exposure = record.get("service_exposure_allowed") is True
            license_verified = record.get("license_verified") is True
            allowed = service_exposure and license_verified
            if not license_verified:
                reason = "license_review_required"
                warnings.append("license_review_required")
            elif not service_exposure:
                reason = "service_exposure_not_authorized"
                warnings.append("service_exposure_not_authorized")
            else:
                reason = "approved_for_service_exposure"
            return SourceAccessDecision(
                dataset_id=source,
                access_mode=self.access_mode,
                allowed=allowed,
                reason=reason,
                registry_record=record,
                warnings=tuple(warnings),
            )

        isolated = record.get("isolated_from_existing_splits") is True
        local_ready = self._local_asset_ready(source, record)
        allowed = isolated and local_ready
        if not isolated:
            reason = "source_not_isolated_from_existing_splits"
            warnings.append(reason)
        elif not local_ready:
            reason = "local_audited_asset_unavailable"
            warnings.append(reason)
        else:
            reason = "local_audit_only"
            warnings.extend(("local_audit_only", "service_exposure_not_authorized"))
            if record.get("license_verified") is not True:
                warnings.append("license_review_required")
        return SourceAccessDecision(
            dataset_id=source,
            access_mode=LOCAL_AUDIT_ACCESS_MODE,
            allowed=allowed,
            reason=reason,
            registry_record=record,
            warnings=tuple(dict.fromkeys(warnings)),
        )

    @staticmethod
    def _local_asset_ready(source: str, record: Mapping[str, Any]) -> bool:
        if source in {"materials_project", "jarvis"}:
            return (
                record.get("local_raw_files_present") is True
                and bool(record.get("local_raw_audit_report_path"))
            )
        if source == "starrydata2":
            return record.get("staging_status") == "verified"
        return False
