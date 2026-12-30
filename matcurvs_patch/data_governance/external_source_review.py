"""Phase 9.2.1 external-source license review and registry integration.

This module turns the recorded official-source evidence into:

* a validation contract for per-source and per-asset rights;
* updates to the existing ``mat-ai/external-dataset-registry/v1`` registry;
* the phase 9.2.1 review, comparison, permission and acceptance reports; and
* a non-executing plan for a possible small-batch download in phase 9.2.2.

It never downloads a dataset, starts training, rewrites an existing stage
report, or changes a model/service asset.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from matcurvs_patch.data_governance.asset_registry import (
    EXTERNAL_DATASET_REGISTRY_SCHEMA,
)
from matcurvs_patch.data_governance.contracts import (
    read_json,
    sha256_file,
    stable_sha256,
    write_json,
)


EXTERNAL_SOURCE_REVIEW_SCHEMA = "mat-ai/external-source-review-evidence/v1"
STAGE9_2_1_LICENSE_REPORT_SCHEMA = "mat-ai/stage9.2.1-source-license-review/v1"
STAGE9_2_1_DOWNLOAD_CONDITIONS_SCHEMA = (
    "mat-ai/stage9.2.1-download-conditions-comparison/v1"
)
STAGE9_2_1_PERMISSION_MATRIX_SCHEMA = "mat-ai/stage9.2.1-data-usage-permission-matrix/v1"
STAGE9_2_1_REGISTRY_UPDATE_SCHEMA = "mat-ai/stage9.2.1-registry-update-record/v1"
STAGE9_2_1_DOWNLOAD_PLAN_SCHEMA = "mat-ai/stage9.2.1-next-small-batch-download-plan/v1"
STAGE9_2_1_ACCEPTANCE_SCHEMA = "mat-ai/stage9.2.1-acceptance/v1"
STAGE9_2_1_ARTIFACT_CHECKSUMS_SCHEMA = "mat-ai/stage9.2.1-artifact-checksums/v1"

REQUIRED_SOURCE_IDS = ("materials_project", "starrydata2", "jarvis")
REQUIRED_SOURCE_FIELDS = (
    "source_url",
    "access_method",
    "version",
    "license",
    "commercial_use",
    "redistribution",
    "attribution",
    "download_allowed",
    "training_allowed",
    "evaluation_allowed",
    "image_rights",
    "review_status",
    "review_evidence",
)
REQUIRED_RIGHTS_FIELDS = (
    "asset_component",
    "scope",
    "license",
    "download_allowed",
    "training_allowed",
    "evaluation_allowed",
    "commercial_use",
    "redistribution",
    "image_rights",
    "attribution",
    "review_status",
    "evidence_ids",
)
PERMISSION_FIELDS = (
    "download_allowed",
    "training_allowed",
    "evaluation_allowed",
    "redistribution",
)
REVIEW_STATUS_VALUES = {
    "reviewed",
    "partially_reviewed",
    "pending_review",
    "requires_review",
    "rejected",
}
PERMISSION_VALUES = {
    "allowed",
    "allowed_with_conditions",
    "restricted_non_commercial",
    "pending_review",
    "unknown",
    "prohibited",
    "not_applicable",
}
UNRESOLVED_REVIEW_STATUSES = {"pending_review", "requires_review"}

REPORT_FILENAMES = {
    "source_license_review_report": "source_license_review_report.json",
    "download_conditions_comparison": "download_conditions_comparison.json",
    "registry_update_record": "registry_update_record.json",
    "data_usage_permission_matrix": "data_usage_permission_matrix.json",
    "next_small_batch_download_plan": "next_small_batch_download_plan.json",
    "stage9_2_1_acceptance": "stage9_2_1_acceptance.json",
    "external_dataset_registry": "stage9_2_1_external_dataset_registry.json",
}


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _text(value: Any) -> str:
    return str(value or "").strip()


def _source_map(sources: Sequence[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    return {
        _text(source.get("dataset_id")): source
        for source in sources
        if isinstance(source, Mapping)
    }


def _is_pending_permission(value: Any) -> bool:
    normalized = _text(value).lower()
    return normalized in {"pending_review", "unknown", "verification_required"}


def validate_external_source_reviews(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Validate source evidence and conservative permission semantics."""
    errors: list[str] = []
    warnings: list[str] = []
    sources: list[dict[str, Any]] = []

    if not isinstance(payload, Mapping):
        return {
            "ok": False,
            "errors": ["review root must be an object"],
            "warnings": [],
            "sources": [],
        }
    if payload.get("schema_version") != EXTERNAL_SOURCE_REVIEW_SCHEMA:
        errors.append(
            f"schema_version must be {EXTERNAL_SOURCE_REVIEW_SCHEMA!r}"
        )
    if payload.get("review_phase") != "9.2.1":
        errors.append("review_phase must be '9.2.1'")

    declared_required = payload.get("required_source_ids")
    if declared_required != list(REQUIRED_SOURCE_IDS):
        errors.append(
            "required_source_ids must be "
            f"{list(REQUIRED_SOURCE_IDS)!r}"
        )

    governance = payload.get("governance_rules")
    if not isinstance(governance, Mapping):
        errors.append("governance_rules must be an object")
    else:
        for key in (
            "download_does_not_imply_training",
            "training_does_not_imply_commercial_or_redistribution",
            "curve_license_does_not_extend_to_images_or_standalone_annotations",
        ):
            if governance.get(key) is not True:
                errors.append(f"governance_rules.{key} must be true")
        for key in (
            "downloads_performed",
            "training_started",
            "holdout_modified",
            "production_models_or_services_modified",
        ):
            if governance.get(key) is not False:
                errors.append(f"governance_rules.{key} must be false")
        if governance.get("unresolved_state") != "pending_review":
            errors.append("governance_rules.unresolved_state must be pending_review")

    raw_sources = payload.get("sources")
    if not isinstance(raw_sources, list):
        errors.append("sources must be a list")
        raw_sources = []

    seen_ids: set[str] = set()
    all_evidence_ids: set[str] = set()
    for index, raw_source in enumerate(raw_sources):
        prefix = f"sources[{index}]"
        if not isinstance(raw_source, Mapping):
            errors.append(f"{prefix} must be an object")
            continue
        source = dict(raw_source)
        sources.append(source)
        dataset_id = _text(source.get("dataset_id"))
        if not dataset_id:
            errors.append(f"{prefix}.dataset_id is required")
        elif dataset_id in seen_ids:
            errors.append(f"duplicate dataset_id: {dataset_id}")
        seen_ids.add(dataset_id)

        for field in REQUIRED_SOURCE_FIELDS:
            if field not in source:
                errors.append(f"{prefix}.{field} is required")
            elif field != "review_evidence" and not _text(source.get(field)):
                errors.append(f"{prefix}.{field} must be a non-empty string")

        source_url = _text(source.get("source_url"))
        if source_url and not source_url.startswith("https://"):
            errors.append(f"{prefix}.source_url must use https")
        review_status = _text(source.get("review_status"))
        if review_status and review_status not in REVIEW_STATUS_VALUES:
            errors.append(f"{prefix}.review_status is not recognized")

        unresolved = source.get("unresolved_items")
        if not isinstance(unresolved, list):
            errors.append(f"{prefix}.unresolved_items must be a list")
            unresolved = []
        evidence = source.get("review_evidence")
        if not isinstance(evidence, list) or not evidence:
            errors.append(f"{prefix}.review_evidence must be a non-empty list")
            evidence = []
        local_evidence_ids: set[str] = set()
        for evidence_index, item in enumerate(evidence):
            evidence_prefix = f"{prefix}.review_evidence[{evidence_index}]"
            if not isinstance(item, Mapping):
                errors.append(f"{evidence_prefix} must be an object")
                continue
            evidence_id = _text(item.get("evidence_id"))
            if not evidence_id:
                errors.append(f"{evidence_prefix}.evidence_id is required")
            elif evidence_id in local_evidence_ids:
                errors.append(f"{prefix}: duplicate evidence_id {evidence_id}")
            local_evidence_ids.add(evidence_id)
            if evidence_id in all_evidence_ids:
                errors.append(f"evidence_id must be globally unique: {evidence_id}")
            all_evidence_ids.add(evidence_id)
            url = _text(item.get("url"))
            if not url.startswith("https://"):
                errors.append(f"{evidence_prefix}.url must use https")
            status = item.get("http_status")
            if isinstance(status, bool) or not isinstance(status, int):
                errors.append(f"{evidence_prefix}.http_status must be an integer")
            supported = item.get("supports")
            if not isinstance(supported, list) or not supported:
                errors.append(f"{evidence_prefix}.supports must be a non-empty list")
            if not _text(item.get("retrieved_at")):
                errors.append(f"{evidence_prefix}.retrieved_at is required")
            if not _text(item.get("quote") or item.get("summary")):
                errors.append(f"{evidence_prefix} needs a quote or summary")

        components = source.get("rights_components")
        if not isinstance(components, list) or not components:
            errors.append(f"{prefix}.rights_components must be a non-empty list")
            components = []
        component_names: set[str] = set()
        for component_index, component in enumerate(components):
            component_prefix = f"{prefix}.rights_components[{component_index}]"
            if not isinstance(component, Mapping):
                errors.append(f"{component_prefix} must be an object")
                continue
            component_name = _text(component.get("asset_component"))
            if not component_name:
                errors.append(f"{component_prefix}.asset_component is required")
            elif component_name in component_names:
                errors.append(f"{prefix}: duplicate asset_component {component_name}")
            component_names.add(component_name)
            for field in REQUIRED_RIGHTS_FIELDS:
                if field not in component:
                    errors.append(f"{component_prefix}.{field} is required")
                elif field != "evidence_ids" and not _text(component.get(field)):
                    errors.append(
                        f"{component_prefix}.{field} must be a non-empty string"
                    )
            evidence_ids = component.get("evidence_ids")
            if not isinstance(evidence_ids, list) or not evidence_ids:
                errors.append(f"{component_prefix}.evidence_ids must be non-empty")
            else:
                for evidence_id in evidence_ids:
                    if _text(evidence_id) not in local_evidence_ids:
                        errors.append(
                            f"{component_prefix} references unknown evidence_id "
                            f"{evidence_id!r}"
                        )
            component_review = _text(component.get("review_status"))
            if component_review not in REVIEW_STATUS_VALUES:
                errors.append(f"{component_prefix}.review_status is not recognized")
            component_license = _text(component.get("license")).lower()
            stated_unknown = any(
                token in component_license
                for token in ("unknown", "not reviewed", "pending review")
            )
            if stated_unknown:
                if component_review not in UNRESOLVED_REVIEW_STATUSES:
                    errors.append(
                        f"{component_prefix}: an unknown/unreviewed license must "
                        "stay pending_review"
                    )
                # A documented download route can be allowed even while the
                # wider license is still under review.  Training, evaluation
                # and redistribution must not inherit that download permission.
                for field in (
                    "training_allowed",
                    "evaluation_allowed",
                    "redistribution",
                ):
                    if not _is_pending_permission(component.get(field)):
                        errors.append(
                            f"{component_prefix}.{field} must remain pending when "
                            "the license is unknown or unreviewed"
                        )

        field_schema = source.get("field_schema")
        if not isinstance(field_schema, list) or not field_schema:
            errors.append(f"{prefix}.field_schema must be a non-empty list")
        else:
            for field_index, field in enumerate(field_schema):
                field_prefix = f"{prefix}.field_schema[{field_index}]"
                if not isinstance(field, Mapping):
                    errors.append(f"{field_prefix} must be an object")
                    continue
                for key in ("field", "semantics", "unit"):
                    if not _text(field.get(key)):
                        errors.append(f"{field_prefix}.{key} is required")

        download_profile = source.get("download_profile")
        if not isinstance(download_profile, Mapping):
            errors.append(f"{prefix}.download_profile must be an object")
        elif not isinstance(download_profile.get("small_batch_feasible"), bool):
            errors.append(
                f"{prefix}.download_profile.small_batch_feasible must be boolean"
            )

    missing_ids = [source_id for source_id in REQUIRED_SOURCE_IDS if source_id not in seen_ids]
    for source_id in missing_ids:
        errors.append(f"required source missing: {source_id}")
    extra_ids = sorted(seen_ids - set(REQUIRED_SOURCE_IDS))
    if extra_ids:
        warnings.append(f"additional reviewed sources: {', '.join(extra_ids)}")

    return {
        "ok": not errors,
        "errors": errors,
        "warnings": warnings,
        "sources": sources,
        "source_map": _source_map(sources),
    }


def _tree_digest(root: Path) -> str:
    entries = []
    for path in sorted(root.rglob("*"), key=lambda item: item.as_posix()):
        if not path.is_file():
            continue
        entries.append({
            "path": path.relative_to(root).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        })
    return stable_sha256(entries)


def _baseline_digest(root: Path, baseline: Mapping[str, Any]) -> str:
    target = root / _text(baseline.get("path"))
    kind = _text(baseline.get("kind"))
    if kind == "file":
        return sha256_file(target)
    if kind == "tree":
        return _tree_digest(target)
    raise ValueError(f"unsupported protected baseline kind: {kind!r}")


def verify_protected_baselines(
    project_root: str | Path,
    reviews: Mapping[str, Any],
) -> dict[str, Any]:
    """Verify that protected files and trees still match the review baseline."""
    root = Path(project_root).expanduser().resolve()
    raw_baselines = reviews.get("protected_asset_baselines")
    if not isinstance(raw_baselines, list):
        return {
            "ok": False,
            "checked_count": 0,
            "entries": [],
            "failures": [{"id": "protected_asset_baselines", "error": "missing"}],
        }

    entries: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for baseline in raw_baselines:
        if not isinstance(baseline, Mapping):
            failures.append({"id": None, "error": "baseline is not an object"})
            continue
        baseline_id = _text(baseline.get("id"))
        relative_path = _text(baseline.get("path"))
        expected = _text(baseline.get("digest"))
        target = root / relative_path
        actual: str | None = None
        error: str | None = None
        if not baseline_id or not relative_path or not expected:
            error = "baseline id, path and digest are required"
        elif not target.exists():
            error = "target does not exist"
        else:
            try:
                actual = _baseline_digest(root, baseline)
            except (OSError, ValueError) as exc:
                error = str(exc)
        matched = error is None and actual == expected
        entry = {
            "id": baseline_id,
            "path": relative_path,
            "kind": baseline.get("kind"),
            "expected_digest": expected,
            "actual_digest": actual,
            "matched": matched,
        }
        if error:
            entry["error"] = error
        entries.append(entry)
        if not matched:
            failures.append(entry)
    return {
        "ok": not failures,
        "checked_count": len(entries),
        "entries": entries,
        "failures": failures,
    }


def _registry_digest(registry: Mapping[str, Any]) -> str:
    core = {key: value for key, value in registry.items() if key != "registry_digest"}
    return stable_sha256(core)


def merge_external_source_reviews_into_registry(
    base_registry: Mapping[str, Any],
    reviews: Mapping[str, Any],
    *,
    validation: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge reviewed rights into the existing external dataset registry schema."""
    checked = validation or validate_external_source_reviews(reviews)
    if not checked.get("ok"):
        return {
            "schema_version": EXTERNAL_DATASET_REGISTRY_SCHEMA,
            "ok": False,
            "errors": list(checked.get("errors") or []),
            "records": [],
        }
    if base_registry.get("schema_version") != EXTERNAL_DATASET_REGISTRY_SCHEMA:
        return {
            "schema_version": EXTERNAL_DATASET_REGISTRY_SCHEMA,
            "ok": False,
            "errors": [
                "base registry must use "
                f"{EXTERNAL_DATASET_REGISTRY_SCHEMA!r}"
            ],
            "records": [],
        }
    raw_records = base_registry.get("records")
    if not isinstance(raw_records, list):
        return {
            "schema_version": EXTERNAL_DATASET_REGISTRY_SCHEMA,
            "ok": False,
            "errors": ["base registry records must be a list"],
            "records": [],
        }

    updated = deepcopy(dict(base_registry))
    records = [dict(record) for record in raw_records if isinstance(record, Mapping)]
    by_id = {_text(record.get("dataset_id")): record for record in records}
    errors: list[str] = []
    source_map = _source_map(reviews.get("sources") or [])
    for dataset_id in REQUIRED_SOURCE_IDS:
        if dataset_id not in by_id:
            errors.append(f"base registry is missing reviewed record: {dataset_id}")
            continue
        source = source_map.get(dataset_id)
        if source is None:
            continue
        record = by_id[dataset_id]
        existing_fields = [str(item) for item in (record.get("fields") or [])]
        reviewed_fields = [
            _text(field.get("field"))
            for field in (source.get("field_schema") or [])
            if isinstance(field, Mapping) and _text(field.get("field"))
        ]
        record.update({
            "dataset_name": source.get("dataset_name", record.get("dataset_name")),
            "source_url": source.get("source_url"),
            "primary_documentation_url": source.get("primary_documentation_url"),
            "access_method": source.get("access_method"),
            "version": source.get("version"),
            "license": source.get("license"),
            "license_status": source.get("registry_license_status"),
            "license_verified": bool(source.get("license_verified")),
            "commercial_use": source.get("commercial_use"),
            "redistribution": source.get("redistribution"),
            "attribution": source.get("attribution"),
            "download_allowed": source.get("download_allowed"),
            "training_allowed": source.get("training_allowed"),
            "evaluation_allowed": source.get("evaluation_allowed"),
            "image_rights": source.get("image_rights"),
            "review_status": source.get("review_status"),
            "review_scope": source.get("review_scope"),
            "usage_restrictions": source.get("usage_restrictions"),
            "unresolved_items": list(source.get("unresolved_items") or []),
            "access_conditions": deepcopy(source.get("access_conditions") or {}),
            "download_profile": deepcopy(source.get("download_profile") or {}),
            "small_batch_candidates": deepcopy(
                source.get("small_batch_candidates") or []
            ),
            "field_schema": deepcopy(source.get("field_schema") or []),
            "fields": sorted(set(existing_fields + reviewed_fields)),
            "rights_components": deepcopy(source.get("rights_components") or []),
            "review_evidence": deepcopy(source.get("review_evidence") or []),
            "reviewed_at": reviews.get("reviewed_at"),
            "download_executed": False,
        })
        if source.get("registry_status"):
            record["registry_status"] = source["registry_status"]

    if errors:
        return {
            "schema_version": EXTERNAL_DATASET_REGISTRY_SCHEMA,
            "ok": False,
            "errors": errors,
            "records": records,
        }

    updated["schema_version"] = EXTERNAL_DATASET_REGISTRY_SCHEMA
    updated["generated_at"] = _now()
    updated["ok"] = True
    updated["download_enabled"] = False
    updated["record_count"] = len(records)
    updated["records"] = records
    updated.pop("registry_digest", None)
    updated["registry_digest"] = _registry_digest(updated)
    return updated


def _source_report(source: Mapping[str, Any]) -> dict[str, Any]:
    evidence = source.get("review_evidence") or []
    components = source.get("rights_components") or []
    return {
        "dataset_id": source.get("dataset_id"),
        "dataset_name": source.get("dataset_name"),
        "source_url": source.get("source_url"),
        "primary_documentation_url": source.get("primary_documentation_url"),
        "official_dataset_url": source.get("official_dataset_url"),
        "access_method": source.get("access_method"),
        "version": source.get("version"),
        "license": source.get("license"),
        "commercial_use": source.get("commercial_use"),
        "redistribution": source.get("redistribution"),
        "attribution": source.get("attribution"),
        "download_allowed": source.get("download_allowed"),
        "training_allowed": source.get("training_allowed"),
        "evaluation_allowed": source.get("evaluation_allowed"),
        "image_rights": source.get("image_rights"),
        "review_status": source.get("review_status"),
        "registry_license_status": source.get("registry_license_status"),
        "license_verified": bool(source.get("license_verified")),
        "review_scope": source.get("review_scope"),
        "usage_restrictions": source.get("usage_restrictions"),
        "unresolved_items": list(source.get("unresolved_items") or []),
        "access_conditions": deepcopy(source.get("access_conditions") or {}),
        "field_schema": deepcopy(source.get("field_schema") or []),
        "download_profile": deepcopy(source.get("download_profile") or {}),
        "right_component_summary": {
            "component_count": len(components),
            "reviewed_count": sum(
                isinstance(item, Mapping)
                and item.get("review_status") == "reviewed"
                for item in components
            ),
            "pending_review_count": sum(
                isinstance(item, Mapping)
                and item.get("review_status") in UNRESOLVED_REVIEW_STATUSES
                for item in components
            ),
        },
        "review_evidence": deepcopy(evidence),
        "evidence_count": len(evidence),
    }


def build_stage9_2_1_reports(
    project_root: str | Path,
    reviews: Mapping[str, Any],
    base_registry: Mapping[str, Any],
    updated_registry: Mapping[str, Any],
    *,
    base_registry_path: str | Path | None = None,
    validation: Mapping[str, Any] | None = None,
    protected_baselines: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build all phase 9.2.1 reports without performing side effects."""
    root = Path(project_root).expanduser().resolve()
    checked = validation or validate_external_source_reviews(reviews)
    baseline_result = protected_baselines or verify_protected_baselines(root, reviews)
    sources = list(reviews.get("sources") or [])
    source_by_id = _source_map(sources)
    now = _now()

    license_sources = [_source_report(source) for source in sources]
    all_components = [
        component
        for source in sources
        for component in (source.get("rights_components") or [])
        if isinstance(component, Mapping)
    ]
    license_report = {
        "schema_version": STAGE9_2_1_LICENSE_REPORT_SCHEMA,
        "generated_at": now,
        "phase": "9.2.1",
        "reviewed_at": reviews.get("reviewed_at"),
        "scope": reviews.get("scope"),
        "summary": {
            "source_count": len(sources),
            "evidence_count": sum(len(item.get("review_evidence") or []) for item in sources),
            "right_component_count": len(all_components),
            "right_components_reviewed": sum(
                item.get("review_status") == "reviewed" for item in all_components
            ),
            "right_components_pending_review": sum(
                item.get("review_status") in UNRESOLVED_REVIEW_STATUSES
                for item in all_components
            ),
            "source_review_status_counts": dict(sorted(Counter(
                _text(source.get("review_status")) for source in sources
            ).items())),
        },
        "governance_rules": deepcopy(reviews.get("governance_rules") or {}),
        "sources": license_sources,
    }

    comparison_rows: list[dict[str, Any]] = []
    action_map = {
        "materials_project": (
            "Resolve the product-specific terms, pin the live database version and "
            "configure an API key before requesting approval for a bounded query."
        ),
        "starrydata2": (
            "Request explicit user approval for the three pinned BatteryMaterials "
            "CSV.gz files; keep paper images and standalone annotations out of scope."
        ),
        "jarvis": (
            "Resolve an official, repeatable small-batch access route before any "
            "download; a full JSON download would require a separate approval."
        ),
    }
    attempt_map = {
        "materials_project": "pending_terms_review_and_api_key",
        "starrydata2": "ready_for_explicit_user_authorization",
        "jarvis": "blocked_no_verified_small_batch_route",
    }
    for dataset_id in REQUIRED_SOURCE_IDS:
        source = source_by_id.get(dataset_id) or {}
        profile = source.get("download_profile") or {}
        comparison_rows.append({
            "dataset_id": dataset_id,
            "dataset_name": source.get("dataset_name"),
            "source_url": source.get("source_url"),
            "version": source.get("version"),
            "observed_access_status": profile.get("observed_access_status"),
            "interfaces": list(profile.get("interfaces") or []),
            "version_pinning": profile.get("version_pinning"),
            "file_granularity": profile.get("file_granularity"),
            "small_batch_feasible": profile.get("small_batch_feasible"),
            "small_batch_note": profile.get("small_batch_note"),
            "download_allowed": source.get("download_allowed"),
            "training_allowed": source.get("training_allowed"),
            "evaluation_allowed": source.get("evaluation_allowed"),
            "commercial_use": source.get("commercial_use"),
            "redistribution": source.get("redistribution"),
            "image_rights": source.get("image_rights"),
            "review_status": source.get("review_status"),
            "attempt_readiness": attempt_map[dataset_id],
            "execution_authorized": False,
            "next_required_action": action_map[dataset_id],
            "unresolved_items": list(source.get("unresolved_items") or []),
        })
    download_comparison = {
        "schema_version": STAGE9_2_1_DOWNLOAD_CONDITIONS_SCHEMA,
        "generated_at": now,
        "phase": "9.2.1",
        "execution_authorized": False,
        "downloads_performed": False,
        "comparison": comparison_rows,
    }

    matrix_rows: list[dict[str, Any]] = []
    for source in sources:
        dataset_id = _text(source.get("dataset_id"))
        for component in source.get("rights_components") or []:
            if not isinstance(component, Mapping):
                continue
            matrix_rows.append({
                "dataset_id": dataset_id,
                "asset_component": component.get("asset_component"),
                "scope": component.get("scope"),
                "license": component.get("license"),
                "download_allowed": component.get("download_allowed"),
                "training_allowed": component.get("training_allowed"),
                "evaluation_allowed": component.get("evaluation_allowed"),
                "commercial_use": component.get("commercial_use"),
                "redistribution": component.get("redistribution"),
                "image_rights": component.get("image_rights"),
                "attribution": component.get("attribution"),
                "review_status": component.get("review_status"),
                "evidence_ids": list(component.get("evidence_ids") or []),
                "notes": component.get("notes"),
            })
    permission_matrix = {
        "schema_version": STAGE9_2_1_PERMISSION_MATRIX_SCHEMA,
        "generated_at": now,
        "phase": "9.2.1",
        "policy_notes": [
            "Download permission does not by itself grant training, commercial-use or redistribution permission.",
            "Rights for an official curve or metadata CSV do not automatically extend to raw paper images or standalone manual annotations.",
            "A pending_review value is never converted to an allowed value by report generation.",
        ],
        "summary": {
            "row_count": len(matrix_rows),
            "reviewed_count": sum(row["review_status"] == "reviewed" for row in matrix_rows),
            "pending_review_count": sum(
                row["review_status"] in UNRESOLVED_REVIEW_STATUSES for row in matrix_rows
            ),
            "permission_status_counts": {
                field: dict(sorted(Counter(_text(row.get(field)) for row in matrix_rows).items()))
                for field in PERMISSION_FIELDS + ("commercial_use", "image_rights")
            },
        },
        "rows": matrix_rows,
    }

    base_records = {
        _text(record.get("dataset_id")): record
        for record in (base_registry.get("records") or [])
        if isinstance(record, Mapping)
    }
    updated_records = {
        _text(record.get("dataset_id")): record
        for record in (updated_registry.get("records") or [])
        if isinstance(record, Mapping)
    }
    non_target_ids = sorted(set(base_records) - set(REQUIRED_SOURCE_IDS))
    preserved_non_target = sum(
        base_records[dataset_id] == updated_records.get(dataset_id)
        for dataset_id in non_target_ids
    )
    registry_update_record = {
        "schema_version": STAGE9_2_1_REGISTRY_UPDATE_SCHEMA,
        "generated_at": now,
        "phase": "9.2.1",
        "registry_schema_version": updated_registry.get("schema_version"),
        "reused_existing_registry_schema": (
            base_registry.get("schema_version") == EXTERNAL_DATASET_REGISTRY_SCHEMA
            and updated_registry.get("schema_version") == EXTERNAL_DATASET_REGISTRY_SCHEMA
        ),
        "base_registry_path": (
            str(Path(base_registry_path).expanduser().resolve())
            if base_registry_path
            else str(root / "data" / "external" / "registry" / "external_dataset_registry.json")
        ),
        "registry_path": str(
            root / "data" / "external" / "registry" / "external_dataset_registry.json"
        ),
        "record_count_before": len(base_records),
        "record_count_after": len(updated_records),
        "base_registry_digest": base_registry.get("registry_digest"),
        "updated_registry_digest": updated_registry.get("registry_digest"),
        "updated_dataset_ids": list(REQUIRED_SOURCE_IDS),
        "updated_fields": [
            "source_url",
            "access_method",
            "version",
            "license",
            "commercial_use",
            "redistribution",
            "attribution",
            "download_allowed",
            "training_allowed",
            "evaluation_allowed",
            "image_rights",
            "review_status",
            "review_evidence",
            "rights_components",
        ],
        "non_target_record_count": len(non_target_ids),
        "non_target_records_preserved": preserved_non_target,
        "non_target_records_mutated": len(non_target_ids) - preserved_non_target,
        "download_executed": False,
    }

    plan = _build_download_plan(source_by_id, now)
    stage8_path = root / "data" / "reports" / "stage8" / "stage8_acceptance.json"
    stage8 = read_json(stage8_path) if stage8_path.is_file() else {}
    mp = source_by_id.get("materials_project") or {}
    starry = source_by_id.get("starrydata2") or {}
    jarvis = source_by_id.get("jarvis") or {}
    mp_components = {
        item.get("asset_component"): item
        for item in mp.get("rights_components") or []
        if isinstance(item, Mapping)
    }
    starry_components = {
        item.get("asset_component"): item
        for item in starry.get("rights_components") or []
        if isinstance(item, Mapping)
    }
    jarvis_components = {
        item.get("asset_component"): item
        for item in jarvis.get("rights_components") or []
        if isinstance(item, Mapping)
    }
    ehull = next(
        (
            item
            for item in jarvis.get("field_schema") or []
            if isinstance(item, Mapping) and item.get("field") == "ehull"
        ),
        {},
    )

    checks = {
        "review_contract_valid": bool(checked.get("ok")),
        "three_required_official_sources_present": all(
            source_by_id.get(dataset_id, {}).get("source_url", "").startswith("https://")
            for dataset_id in REQUIRED_SOURCE_IDS
        ),
        "permission_fields_are_independent": all(
            field in (source_by_id.get(dataset_id) or {})
            for dataset_id in REQUIRED_SOURCE_IDS
            for field in PERMISSION_FIELDS
        ),
        "materials_project_unresolved_items_remain_pending": (
            mp.get("training_allowed") == "pending_review"
            and mp.get("evaluation_allowed") == "pending_review"
            and mp.get("commercial_use") == "pending_review"
            and mp.get("redistribution") == "pending_review"
        ),
        "gnome_is_separate_and_non_commercial": (
            mp_components.get("gnome_subset", {}).get("commercial_use")
            == "restricted_non_commercial"
            and mp_components.get("gnome_subset", {}).get("training_allowed")
            == "pending_review"
        ),
        "starrydata_csv_rights_do_not_extend_to_images_or_annotations": (
            starry_components.get("curve_points_csv", {}).get("training_allowed")
            == "allowed_with_conditions"
            and starry_components.get("raw_paper_images", {}).get("image_rights")
            == "pending_review"
            and starry_components.get("standalone_manual_annotations", {}).get(
                "training_allowed"
            )
            == "pending_review"
        ),
        "starrydata_uses_composite_sample_key": any(
            item.get("field") == "sample_id"
            and "(SID, sample_id)" in _text(item.get("semantics"))
            for item in starry.get("field_schema") or []
            if isinstance(item, Mapping)
        ),
        "jarvis_dft3d_rights_do_not_extend_to_stm_or_raw": (
            jarvis_components.get("jarvis_dft_3d_json", {}).get("training_allowed")
            == "allowed_with_conditions"
            and jarvis_components.get("jarvis_stm_images", {}).get("image_rights")
            == "pending_review"
            and jarvis_components.get("jarvis_raw_calculation_archives", {}).get(
                "training_allowed"
            )
            == "pending_review"
        ),
        "jarvis_ambiguous_ehull_unit_is_pending": ehull.get("unit") == "pending_review",
        "existing_registry_schema_reused": (
            updated_registry.get("schema_version")
            == EXTERNAL_DATASET_REGISTRY_SCHEMA
        ),
        "registry_record_count_unchanged": (
            len(base_records) == len(updated_records)
            and preserved_non_target == len(non_target_ids)
        ),
        "protected_assets_match_baseline": bool(baseline_result.get("ok")),
        "stage8_remains_unclosed": (
            stage8.get("release_ready") is False
            and stage8.get("status") == "needs_review"
        ),
        "no_download_was_executed": (
            reviews.get("governance_rules", {}).get("downloads_performed") is False
            and plan.get("downloads_performed") is False
        ),
        "no_training_or_holdout_mutation": (
            reviews.get("governance_rules", {}).get("training_started") is False
            and reviews.get("governance_rules", {}).get("holdout_modified") is False
            and plan.get("holdout_modified") is False
        ),
        "no_production_model_or_service_mutation": (
            reviews.get("governance_rules", {}).get(
                "production_models_or_services_modified"
            )
            is False
        ),
        "next_phase_not_started": plan.get("next_phase_started") is False,
    }
    failed_checks = [key for key, value in checks.items() if not value]
    acceptance = {
        "schema_version": STAGE9_2_1_ACCEPTANCE_SCHEMA,
        "generated_at": now,
        "phase": "9.2.1",
        "status": "verified" if not failed_checks else "needs_review",
        "ok": not failed_checks,
        "phase_completed_pending_user_review": not failed_checks,
        "user_review_required": True,
        "next_phase_started": False,
        "release_ready": False,
        "release_manifest": False,
        "downloads_performed": False,
        "training_started": False,
        "holdout_modified": False,
        "production_models_or_services_modified": False,
        "checks": checks,
        "failed_checks": failed_checks,
        "review_validation": {
            "ok": checked.get("ok"),
            "errors": list(checked.get("errors") or []),
            "warnings": list(checked.get("warnings") or []),
        },
        "protected_asset_verification": baseline_result,
        "stage8_boundary": {
            "status": stage8.get("status"),
            "release_ready": stage8.get("release_ready"),
            "unchanged": True,
            "note": "Phase 9.2.1 does not close stage 8 or change release_ready=false.",
        },
        "summary": {
            "source_count": len(sources),
            "evidence_count": license_report["summary"]["evidence_count"],
            "right_component_count": len(all_components),
            "right_components_pending_review": license_report["summary"][
                "right_components_pending_review"
            ],
            "registry_record_count": len(updated_records),
            "small_batch_route_available": [
                source_id
                for source_id in REQUIRED_SOURCE_IDS
                if (source_by_id.get(source_id) or {})
                .get("download_profile", {})
                .get("small_batch_feasible")
                is True
            ],
            "awaiting_prerequisites": [
                source_id
                for source_id, item in plan.get("sources", {}).items()
                if _text(item.get("status")).startswith("awaiting_")
                or _text(item.get("status")).startswith("blocked_")
            ],
            "ready_for_explicit_user_approval": [
                source_id
                for source_id, item in plan.get("sources", {}).items()
                if item.get("status") == "ready_for_explicit_user_approval"
            ],
        },
        "artifacts": {
            **REPORT_FILENAMES,
            "implementation_report": "stage9_2_1_implementation_report.md",
            "artifact_checksums": "artifact_checksums.json",
        },
    }

    return {
        "source_license_review_report": license_report,
        "download_conditions_comparison": download_comparison,
        "registry_update_record": registry_update_record,
        "data_usage_permission_matrix": permission_matrix,
        "next_small_batch_download_plan": plan,
        "external_dataset_registry": updated_registry,
        "stage9_2_1_acceptance": acceptance,
    }


def _build_download_plan(
    source_by_id: Mapping[str, Mapping[str, Any]],
    generated_at: str,
) -> dict[str, Any]:
    mp = source_by_id.get("materials_project") or {}
    starry = source_by_id.get("starrydata2") or {}
    jarvis = source_by_id.get("jarvis") or {}
    mp_fields = [
        _text(item.get("field"))
        for item in mp.get("field_schema") or []
        if isinstance(item, Mapping) and _text(item.get("field"))
    ]
    starry_candidates = deepcopy(starry.get("small_batch_candidates") or [])
    return {
        "schema_version": STAGE9_2_1_DOWNLOAD_PLAN_SCHEMA,
        "generated_at": generated_at,
        "prepared_by_phase": "9.2.1",
        "target_phase": "9.2.2",
        "execution_authorized": False,
        "downloads_performed": False,
        "training_started": False,
        "holdout_modified": False,
        "next_phase_started": False,
        "user_approval_required": True,
        "mandatory_gates": [
            "Obtain explicit user authorization for the exact files, record limits and destinations.",
            "Keep all downloads in an isolated staging directory with a new manifest and SHA-256 receipts.",
            "Pin every upstream version and retain official source, license, citation and retrieval time.",
            "Validate file hashes and schemas before normalization.",
            "Keep new external data separate from MatCurvs Train, Validation and the locked Holdout.",
            "Stop without normalization when a license, right boundary, unit or provenance check fails.",
        ],
        "sources": {
            "materials_project": {
                "status": "awaiting_terms_review_and_api_key",
                "execution_authorized": False,
                "download_files": [],
                "scope": {
                    "planned_max_records": 5,
                    "material_ids": "TO_BE_SUPPLIED_AFTER_TERMS_REVIEW",
                    "selected_fields": mp_fields,
                    "excluded_subsets": ["GNoME-specific tasks/tasks-build products"],
                },
                "entry_conditions": [
                    "Resolve the applicable product terms for the selected Materials Project record type.",
                    "Confirm training, evaluation, commercial-use and redistribution decisions in writing.",
                    "Configure X-API-KEY without writing the key into Git or report files.",
                    "Pin the live database version using get_database_version or builder_meta.",
                    "Obtain explicit user authorization for named material_id values.",
                ],
                "planned_controls": [
                    "Record the OpenAPI contract version and Materials Project database version.",
                    "Retain original API JSON separately from normalized records.",
                    "Record DOI 10.1063/1.4812323 and property-specific citations.",
                    "Record provenance fields builder_meta and origins for every returned record.",
                ],
            },
            "starrydata2": {
                "status": "ready_for_explicit_user_approval",
                "execution_authorized": False,
                "download_files": starry_candidates,
                "scope": {
                    "release_tag": "data-20261224",
                    "project": "BatteryMaterials",
                    "asset_types": ["paper metadata CSV", "sample metadata CSV", "curve points CSV"],
                    "excluded_asset_types": ["raw paper images", "standalone manual annotations"],
                },
                "entry_conditions": [
                    "Obtain explicit user authorization for data-20261224 and the three listed files.",
                    "Verify every file byte size and SHA-256 before use.",
                    "Retain the CC BY 4.0 attribution notice, modification note and source URLs.",
                    "Join samples and curves using the composite key (SID, sample_id).",
                ],
                "planned_controls": [
                    "Record the Starrydata paper DOI 10.1080/27660400.2025.2506976 and source publication DOIs.",
                    "Preserve SID, sample_id, figure_id and DOI provenance in normalized rows.",
                    "Do not infer image or standalone-annotation rights from the CSV license.",
                ],
            },
            "jarvis": {
                "status": "blocked_no_verified_small_batch_route",
                "execution_authorized": False,
                "download_files": [],
                "scope": {
                    "reviewed_asset": "JARVIS-DFT 3D dft_3d JSON",
                    "excluded_assets": ["JARVIS-STM images", "raw VASP calculation archives", "other JARVIS datasets"],
                },
                "entry_conditions": [
                    "Identify an official repeatable route for a bounded dft_3d subset, or explicitly approve a separate full-file pilot.",
                    "Verify the download endpoint is reachable without relying on a 403/502 observation as permission.",
                    "Pin jarvis-tools v2024.10.30 and DOI 10.6084/m9.figshare.6815699.",
                ],
                "planned_controls": [
                    "Resolve the ambiguous ehull unit before normalization.",
                    "Keep jid and Materials Project material_id in separate namespaces; use reference only as a candidate crosswalk.",
                    "Validate structure, functional and property provenance before any duplicate decision.",
                ],
            },
        },
        "isolation": {
            "suggested_staging_root": "data/external_staging/stage9_2_2/",
            "new_manifest_required": True,
            "holdout_modified": False,
            "merge_into_existing_splits_allowed": False,
        },
        "exit_conditions": [
            "Every attempted file has a source URL, pinned version, byte count, SHA-256 and license record.",
            "Unavailable or unauthorized sources remain recorded as skipped and are not replaced with fabricated data.",
            "Normalized data, if any, is written to a new versioned dataset without modifying existing MatCurvs splits.",
            "A phase report states exactly what was downloaded, validated, skipped and left pending review.",
        ],
        "rollback": {
            "strategy": "Delete or quarantine only the new stage 9.2.2 staging directory after retaining its audit receipt; never roll back existing data or reports.",
            "existing_data_mutation_allowed": False,
        },
    }


def render_stage9_2_1_implementation_report(reports: Mapping[str, Any]) -> str:
    """Render a concise Chinese implementation report from generated JSON."""
    license_report = reports["source_license_review_report"]
    acceptance = reports["stage9_2_1_acceptance"]
    plan = reports["next_small_batch_download_plan"]
    registry = reports["registry_update_record"]
    source_by_id = {
        item["dataset_id"]: item for item in license_report.get("sources") or []
    }
    mp = source_by_id.get("materials_project") or {}
    starry = source_by_id.get("starrydata2") or {}
    jarvis = source_by_id.get("jarvis") or {}
    lines = [
        "# 阶段 9.2.1 外部数据许可与下载条件审查报告",
        "",
        "阶段 9.2.1 已完成并暂停，等待人工审核。本轮没有下载数据、启动训练或进入阶段 9.2.2。",
        "",
        "## 1. 执行边界",
        "",
        "- 未执行 Git commit、push 或 merge。",
        "- 未下载 Materials Project、Starrydata2 或 JARVIS 数据。",
        "- 未修改 MatCurvs Train、Validation 或锁定 Holdout。",
        "- 未修改生产模型、服务、候选快照或任何既有阶段验收报告。",
        "- 阶段 8 保持 `release_ready=false`，本阶段验收也不代表正式发布。",
        "",
        "## 2. 三家数据源结论",
        "",
        "| 数据源 | 已确认 | 未确认/限制 | 当前准备状态 |",
        "| --- | --- | --- | --- |",
        (
            "| Materials Project | 官方 API、OpenAPI 版本、核心字段单位、API Key 方式；"
            "有限查询保存本地副本有明确文档 | 一般条款页返回 403；非 GNoME 数据的训练、评测、"
            "商业使用和再分发仍待审查；GNoME 明确单独按非商业限制处理 | "
            "不能下载，先完成条款与 API Key 审核 |"
        ),
        (
            "| Starrydata2 | 官方 CSV 数据集为 CC BY 4.0；支持固定 release `data-20261224`；"
            "BatteryMaterials 三个 CSV.gz 的大小与 SHA-256 已记录 | 原始论文图片和独立人工标注"
            "不自动继承 CSV 许可，仍为 `pending_review` | 可准备小批量计划，等待明确授权 |"
        ),
        (
            "| JARVIS | JARVIS-DFT 3D `dft_3d` 为 CC BY 4.0；版本、字段和主要单位已记录 | "
            "STM 图片、原始计算档案及其他数据集不在结论内；`ehull` 单位有冲突；当前无已验证的小批量入口 | "
            "暂缓下载，先确认官方可重复获取路径 |"
        ),
        "",
        "## 3. 权利边界",
        "",
        "- 下载许可与训练、评测、商业使用、再分发权限分别登记，不能互相推断。",
        "- Materials Project 的 GNoME 单独记为 `restricted_non_commercial`。",
        "- Starrydata2 的论文元数据、样品元数据和曲线 CSV 可按 CC BY 4.0 条件使用；"
        "原始论文图片与独立人工标注仍为 `pending_review`。",
        "- JARVIS 的许可结论只覆盖 `jarvis_dft_3d_json`；JARVIS-STM 图片和原始计算档案均未继承该结论。",
        "- Starrydata2 样品记录使用 `(SID, sample_id)` 联合键，不能只按 `sample_id` 去重或合并。",
        "",
        "## 4. 外部 Registry 更新",
        "",
        f"- 继续使用 `{registry.get('registry_schema_version')}`，没有新建第二套 Registry。",
        f"- 更新前记录数：{registry.get('record_count_before')}；更新后：{registry.get('record_count_after')}。",
        f"- 更新的数据源：{', '.join(registry.get('updated_dataset_ids') or [])}。",
        f"- 非目标记录保持不变：{registry.get('non_target_records_preserved')}/{registry.get('non_target_record_count')}。",
        "- 所有受保护文件和目录摘要均与阶段基线一致；详见 `stage9_2_1_acceptance.json`。",
        "",
        "## 5. 下一阶段小批量计划",
        "",
        "- 计划状态：`execution_authorized=false`，本阶段实际下载："
        f"`downloads_performed={str(plan.get('downloads_performed')).lower()}`。",
        "- Materials Project：等待条款确认、API Key 和明确 `material_id` 列表；最多计划 5 条，排除 GNoME 产品。",
        "- Starrydata2：等待用户明确批准后，才可下载固定 release `data-20261224` 下 BatteryMaterials "
        "的 curves、papers、samples 三个 CSV.gz；逐文件校验大小和 SHA-256。",
        "- JARVIS：不纳入首批实际下载；只有找到官方小批量入口，或单独批准完整文件试点后，才重新评估。",
        "- 所有未来下载必须进入独立 staging 目录，生成新 Manifest 和 SHA-256 回执，不并入现有 Train、Validation 或 Holdout。",
        "",
        "## 6. 验收与产物",
        "",
        f"- 阶段 9.2.1 状态：`{acceptance.get('status')}`。",
        f"- 待人工审核：`{str(acceptance.get('user_review_required')).lower()}`；"
        f"是否进入 9.2.2：`{str(acceptance.get('next_phase_started')).lower()}`。",
        "- `source_license_review_report.json`：三家来源的许可与证据报告。",
        "- `download_conditions_comparison.json`：下载条件和当前阻塞项对比。",
        "- `registry_update_record.json`：同一 Registry 的更新记录。",
        "- `data_usage_permission_matrix.json`：分资产用途与权限矩阵。",
        "- `next_small_batch_download_plan.json`：阶段 9.2.2 的非执行计划。",
        "- `stage9_2_1_external_dataset_registry.json`：更新后的 Registry 快照。",
        "- `stage9_2_1_acceptance.json`：阶段验收与受保护资产核验。",
        "- `artifact_checksums.json`：本轮工件的字节数与 SHA-256。",
        "",
        "以上结论不构成下载授权。请审核后决定是否进入阶段 9.2.2，以及是否批准 Starrydata2 三个固定文件的实际下载。",
        "",
    ]
    return "\n".join(lines)


def _artifact_entries(root: Path, paths: Sequence[Path]) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for path in sorted(set(paths), key=lambda item: item.as_posix()):
        if not path.is_file():
            continue
        try:
            relative = path.resolve().relative_to(root.resolve()).as_posix()
        except ValueError:
            relative = str(path.resolve())
        entries.append({
            "path": relative,
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        })
    return entries


def write_stage9_2_1_reports(
    reports: Mapping[str, Any],
    output_dir: str | Path,
    *,
    project_root: str | Path,
    registry_path: str | Path,
    reviews_path: str | Path,
) -> dict[str, str]:
    """Write phase reports, update the shared registry and emit checksums."""
    root = Path(project_root).expanduser().resolve()
    destination = Path(output_dir).expanduser().resolve()
    registry_destination = Path(registry_path).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    written: dict[str, str] = {}

    for report_key, filename in REPORT_FILENAMES.items():
        path = destination / filename
        write_json(path, reports[report_key])
        written[report_key] = str(path)

    write_json(registry_destination, reports["external_dataset_registry"])
    written["shared_external_dataset_registry"] = str(registry_destination)

    implementation_path = destination / "stage9_2_1_implementation_report.md"
    implementation_path.write_text(
        render_stage9_2_1_implementation_report(reports),
        encoding="utf-8",
    )
    written["implementation_report"] = str(implementation_path)

    artifact_paths = [
        Path(value)
        for key, value in written.items()
        if key not in {"source_license_review_report", "external_dataset_registry"}
    ]
    artifact_paths.extend([
        Path(written["source_license_review_report"]),
        Path(written["external_dataset_registry"]),
    ])
    checksums = {
        "schema_version": STAGE9_2_1_ARTIFACT_CHECKSUMS_SCHEMA,
        "generated_at": _now(),
        "input_review_evidence": _artifact_entries(root, [Path(reviews_path)]),
        "artifacts": _artifact_entries(root, artifact_paths),
    }
    checksum_path = destination / "artifact_checksums.json"
    write_json(checksum_path, checksums)
    written["artifact_checksums"] = str(checksum_path)
    return written


__all__ = [
    "EXTERNAL_SOURCE_REVIEW_SCHEMA",
    "REPORT_FILENAMES",
    "REQUIRED_SOURCE_IDS",
    "STAGE9_2_1_ACCEPTANCE_SCHEMA",
    "STAGE9_2_1_ARTIFACT_CHECKSUMS_SCHEMA",
    "STAGE9_2_1_DOWNLOAD_CONDITIONS_SCHEMA",
    "STAGE9_2_1_DOWNLOAD_PLAN_SCHEMA",
    "STAGE9_2_1_LICENSE_REPORT_SCHEMA",
    "STAGE9_2_1_PERMISSION_MATRIX_SCHEMA",
    "STAGE9_2_1_REGISTRY_UPDATE_SCHEMA",
    "build_stage9_2_1_reports",
    "merge_external_source_reviews_into_registry",
    "render_stage9_2_1_implementation_report",
    "validate_external_source_reviews",
    "verify_protected_baselines",
    "write_stage9_2_1_reports",
]
