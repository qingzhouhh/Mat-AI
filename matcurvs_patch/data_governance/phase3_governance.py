"""Read-only ROADMAP Phase 3 views over existing data-governance stores.

This module does not introduce a second registry or dataset store.  It
projects the existing external-source review evidence, dataset governance
manifests, holdout lock, and frozen independent-reference benchmark into one
auditable view.  Unknown or incomplete permissions always fail closed for
training, evaluation, production, and external exposure.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from matcurvs_patch.data_governance.asset_registry import (
    EXTERNAL_DATASET_REGISTRY_SCHEMA,
)
from matcurvs_patch.data_governance.contracts import (
    read_json,
    sha256_file,
    stable_sha256,
)
from matcurvs_patch.data_governance.external_source_review import (
    EXTERNAL_SOURCE_REVIEW_SCHEMA,
    REQUIRED_SOURCE_IDS,
    validate_external_source_reviews,
)
from matcurvs_patch.data_governance.splitting import SUPPORTED_GROUP_KEYS
from matcurvs_patch.data_governance.unified_registry import (
    ACCESS_LEVELS,
    APPROVAL_FIELDS,
    build_permission_view,
    permission_decision,
)
from matcurvs_patch.data_governance.validation import (
    validate_governance_dataset,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PHASE3_VIEW_SCHEMA = "mat-ai/roadmap-phase3-data-governance-view/v1"

DEFAULT_REVIEWS_REL = Path(
    "configs/data_governance/external_source_reviews.v1.json"
)
DEFAULT_REGISTRY_REL = Path(
    "data/external/registry/stage9_2_3_external_dataset_registry.json"
)
DEFAULT_GOVERNANCE_REL = Path(
    "data/governance/matcurvs_l1_stage4_v1"
)
DEFAULT_BENCHMARK_REL = Path(
    "data/benchmarks/wp9-independent-reference-v1"
)

GOVERNANCE_FILES = (
    "dataset_manifest.json",
    "dataset_report.json",
    "duplicate_report.json",
    "holdout_lock.json",
    "manifest.jsonl",
    "label_manifest.jsonl",
    "split_manifest.json",
)
BENCHMARK_FILES = (
    "freeze.json",
    "manifest.json",
    "split_manifest.json",
    "source_and_license.json",
    "external/source_manifest.json",
)

PHASE3_INPUT_FILES: tuple[tuple[str, str], ...] = (
    (DEFAULT_REVIEWS_REL.as_posix(), "external_source_review_evidence"),
    (DEFAULT_REGISTRY_REL.as_posix(), "external_dataset_registry_snapshot"),
    *(
        (f"{DEFAULT_GOVERNANCE_REL.as_posix()}/{name}", "governance_dataset_file")
        for name in GOVERNANCE_FILES
    ),
    *(
        (f"{DEFAULT_BENCHMARK_REL.as_posix()}/{name}", "frozen_reference_benchmark_file")
        for name in BENCHMARK_FILES
    ),
)

ALLOWED_PERMISSION_VALUES = frozenset({
    "allowed",
    "allowed_with_conditions",
})
PENDING_PERMISSION_VALUES = frozenset({
    "pending_review",
    "requires_review",
    "unknown",
    "verification_required",
})
EVIDENCE_CEILINGS = {
    ("materials_project", "core_summary_and_property_api_records"):
        "pending_review_reference_only",
    ("materials_project", "gnome_subset"):
        "pending_review_restricted_noncommercial_not_approved",
    ("materials_project", "aws_raw_calculation_files"):
        "pending_review_raw_archive_not_approved",
    ("starrydata2", "paper_metadata_csv"):
        "external_metadata_reference_only",
    ("starrydata2", "sample_metadata_csv"):
        "external_metadata_reference_only",
    ("starrydata2", "curve_points_csv"):
        "external_numeric_agreement_only_not_image_truth",
    ("starrydata2", "csv_snapshot_download_and_redistribution"):
        "external_csv_redistribution_reference_only",
    ("starrydata2", "raw_paper_images"):
        "image_rights_unresolved_not_image_truth",
    ("starrydata2", "standalone_manual_annotations"):
        "manual_annotation_status_unresolved_not_human_gold",
    ("jarvis", "jarvis_dft_3d_json"):
        "external_reference_agreement_only_not_matcurvs_gold",
    ("jarvis", "jarvis_stm_images"):
        "image_rights_unresolved_not_image_truth",
    ("jarvis", "jarvis_raw_calculation_archives"):
        "raw_archive_pending_review_not_approved",
}


def _now() -> str:
    return (
        datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def _text(value: Any) -> str:
    return str(value or "").strip()


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, (list, tuple, set)):
        return []
    return [
        str(item)
        for item in value
        if isinstance(item, str) and item.strip()
    ]


def _complete_approval(value: Any) -> bool:
    if not isinstance(value, Mapping):
        return False
    return all(bool(_text(value.get(field))) for field in APPROVAL_FIELDS)


def _relative_path(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.name


def _file_record(path: Path, root: Path, role: str) -> dict[str, Any]:
    exists = path.is_file()
    return {
        "path": _relative_path(path, root),
        "role": role,
        "exists": exists,
        "bytes": path.stat().st_size if exists else None,
        "sha256": sha256_file(path) if exists else None,
    }


def input_fingerprints(
    project_root: str | Path = PROJECT_ROOT,
    *,
    entries: Sequence[tuple[str, str]] = PHASE3_INPUT_FILES,
) -> list[dict[str, Any]]:
    """Return reproducible SHA-256 fingerprints for Phase 3 inputs."""
    root = Path(project_root).expanduser().resolve()
    return [
        _file_record(root / relative, root, role)
        for relative, role in entries
    ]


def _read_json_object(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    if not path.is_file():
        return None, f"missing:{path.name}"
    try:
        payload = read_json(path)
    except (OSError, ValueError) as exc:
        return None, f"invalid_json:{path.name}:{type(exc).__name__}"
    if not isinstance(payload, Mapping):
        return None, f"not_object:{path.name}"
    return dict(payload), None


def _deny_access_levels(
    reason: str = "fail_closed_missing_permission_evidence",
) -> dict[str, dict[str, Any]]:
    return {
        level: {
            "access_level": level,
            "allowed": False,
            "reason": reason,
            "evidence_refs": [],
        }
        for level in ACCESS_LEVELS
    }


def _highest_allowed_level(
    decisions: Mapping[str, Mapping[str, Any]],
) -> str | None:
    return next(
        (
            level
            for level in reversed(ACCESS_LEVELS)
            if isinstance(decisions.get(level), Mapping)
            and decisions[level].get("allowed") is True
        ),
        None,
    )


def _component_alignment_errors(
    review_component: Mapping[str, Any],
    registry_component: Mapping[str, Any] | None,
) -> list[str]:
    component_name = _text(review_component.get("asset_component"))
    if registry_component is None:
        return [f"registry_component_missing:{component_name}"]
    errors: list[str] = []
    for field in (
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
    ):
        if review_component.get(field) != registry_component.get(field):
            errors.append(f"registry_field_mismatch:{component_name}:{field}")
    review_evidence = sorted(_string_list(review_component.get("evidence_ids")))
    registry_evidence = sorted(_string_list(registry_component.get("evidence_ids")))
    if review_evidence != registry_evidence:
        errors.append(f"registry_evidence_mismatch:{component_name}")
    return errors


def evaluate_component_permissions(
    dataset_id: str,
    component: Mapping[str, Any],
    *,
    source_license_verified: bool,
    source_decisions: Mapping[str, Mapping[str, Any]],
    review_contract_ok: bool = True,
    registry_alignment_ok: bool = True,
) -> dict[str, Any]:
    """Evaluate component rights without inheriting unrelated source rights."""
    asset_component = _text(component.get("asset_component"))
    review_status = _text(component.get("review_status"))
    reviewed = review_status == "reviewed"
    evidence_ids = _string_list(component.get("evidence_ids"))
    evidence_refs = [
        f"external_source_review:{dataset_id}:{evidence_id}"
        for evidence_id in evidence_ids
    ]
    review_valid = bool(review_contract_ok and registry_alignment_ok)
    component_evidence_valid = bool(reviewed and evidence_ids and review_valid)

    component_record = {
        "license_verified": bool(
            source_license_verified and component_evidence_valid
        ),
        "local_audit_allowed": component_evidence_valid,
        "research_use_allowed": bool(
            component_evidence_valid
            and _text(component.get("training_allowed"))
            in ALLOWED_PERMISSION_VALUES
        ),
        "production_allowed": bool(
            component_evidence_valid
            and component.get("internal_production_allowed") is True
        ),
        "external_exposure_allowed": bool(
            component_evidence_valid
            and component.get("external_exposure_allowed") is True
            and _text(component.get("redistribution"))
            in ALLOWED_PERMISSION_VALUES
        ),
        "internal_research_approval": deepcopy(
            component.get("internal_research_approval")
        ),
        "service_exposure_approval": deepcopy(
            component.get("service_exposure_approval")
        ),
        "evidence_refs": evidence_refs,
    }
    component_level_decisions = {
        level: permission_decision(component_record, level)
        for level in ACCESS_LEVELS
    }

    decisions: dict[str, dict[str, Any]] = {}
    source_local = isinstance(source_decisions.get("local_only"), Mapping) and (
        source_decisions["local_only"].get("allowed") is True
    )
    local_allowed = bool(source_local and component_evidence_valid)
    if not review_contract_ok:
        local_reason = "external_review_contract_invalid"
    elif not registry_alignment_ok:
        local_reason = "registry_component_alignment_failed"
    elif not reviewed:
        local_reason = "component_review_pending"
    elif not evidence_ids:
        local_reason = "component_evidence_missing"
    elif not source_local:
        local_reason = "source_local_audit_not_verified"
    else:
        local_reason = "allowed_component_local_audit_only"
    decisions["local_only"] = {
        "access_level": "local_only",
        "allowed": local_allowed,
        "reason": local_reason,
        "evidence_refs": evidence_refs,
    }

    for level in ("internal_research", "internal_production", "external_exposure"):
        source_decision = source_decisions.get(level)
        source_allowed = isinstance(source_decision, Mapping) and (
            source_decision.get("allowed") is True
        )
        component_decision = component_level_decisions[level]
        allowed = bool(
            review_contract_ok
            and registry_alignment_ok
            and source_allowed
            and component_decision.get("allowed") is True
        )
        if not review_contract_ok:
            reason = "external_review_contract_invalid"
        elif not registry_alignment_ok:
            reason = "registry_component_alignment_failed"
        elif not source_allowed:
            source_reason = _text(
                source_decision.get("reason") if isinstance(source_decision, Mapping) else ""
            ) or "source_permission_not_approved"
            reason = f"source:{source_reason}"
        elif component_decision.get("allowed") is not True:
            reason = f"component:{component_decision.get('reason') or 'not_approved'}"
        else:
            reason = f"allowed_{level}_source_and_component"
        decisions[level] = {
            "access_level": level,
            "allowed": allowed,
            "reason": reason,
            "evidence_refs": evidence_refs,
        }

    blockers: list[str] = []
    if not review_contract_ok:
        blockers.append("external_review_contract_invalid")
    if not registry_alignment_ok:
        blockers.append("registry_component_alignment_failed")
    if not reviewed:
        blockers.append(f"component_review_status:{review_status or 'missing'}")
    if not source_license_verified:
        blockers.append("source_license_not_verified")
    for field in ("training_allowed", "evaluation_allowed", "redistribution"):
        value = _text(component.get(field)) or "missing"
        if value not in ALLOWED_PERMISSION_VALUES:
            blockers.append(f"{field}:{value}")
    if not _complete_approval(component_record["internal_research_approval"]):
        blockers.append("component_internal_research_approval_missing")
    if not _complete_approval(component_record["service_exposure_approval"]):
        blockers.append("component_service_exposure_approval_missing")

    return {
        "permission_id": f"{dataset_id}::{asset_component}",
        "dataset_id": dataset_id,
        "asset_component": asset_component,
        "review_status": review_status,
        "license": _text(component.get("license")),
        "scope": _text(component.get("scope")),
        "evidence_ids": evidence_ids,
        "review_contract_ok": review_contract_ok,
        "registry_alignment_ok": registry_alignment_ok,
        "raw_rights": deepcopy(dict(component)),
        "access_decisions": decisions,
        "highest_allowed_level": _highest_allowed_level(decisions),
        "evidence_ceiling": EVIDENCE_CEILINGS.get(
            (dataset_id, asset_component),
            "unapproved_component_not_evidence",
        ),
        "promotion_blockers": list(dict.fromkeys(blockers)),
        "fail_closed": True,
    }


def _source_review_summary(validation: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "ok": validation.get("ok") is True,
        "source_count": len(validation.get("sources") or []),
        "error_count": len(validation.get("errors") or []),
        "warning_count": len(validation.get("warnings") or []),
        "errors": list(validation.get("errors") or []),
        "warnings": list(validation.get("warnings") or []),
    }


def build_permission_registry_view(
    reviews: Mapping[str, Any],
    external_registry: Mapping[str, Any],
    *,
    local_audit_policy: Any | None = None,
    generated_at: str | None = None,
) -> dict[str, Any]:
    """Build source and component permission matrices with fail-closed rules."""
    review_validation = validate_external_source_reviews(reviews)
    review_ok = review_validation.get("ok") is True
    source_map = review_validation.get("source_map") or {}

    registry_contract_ok = (
        external_registry.get("schema_version") == EXTERNAL_DATASET_REGISTRY_SCHEMA
        and isinstance(external_registry.get("records"), list)
    )
    registry_records = {
        _text(record.get("dataset_id")): dict(record)
        for record in (external_registry.get("records") or [])
        if isinstance(record, Mapping) and _text(record.get("dataset_id"))
    }
    permission_view = build_permission_view(
        external_registry,
        local_audit_policy=local_audit_policy,
        generated_at=generated_at,
    )
    source_decisions_by_id = {
        _text(item.get("dataset_id")): {
            level: deepcopy(item.get("decisions", {}).get(level, {}))
            for level in ACCESS_LEVELS
        }
        for item in permission_view.get("sources", [])
        if isinstance(item, Mapping) and _text(item.get("dataset_id"))
    }

    component_rows: list[dict[str, Any]] = []
    source_rows: list[dict[str, Any]] = []
    alignment_errors: list[str] = []
    reviewed_source_ids = set(source_map)

    for dataset_id in sorted(reviewed_source_ids | set(registry_records)):
        source_review = source_map.get(dataset_id)
        registry_record = registry_records.get(dataset_id)
        is_reviewed = isinstance(source_review, Mapping)
        raw_decisions = source_decisions_by_id.get(dataset_id, _deny_access_levels())
        effective_source_decisions = (
            raw_decisions
            if registry_contract_ok
            else _deny_access_levels("registry_contract_invalid")
        )
        components = (
            [
                item for item in source_review.get("rights_components", [])
                if isinstance(item, Mapping)
            ]
            if isinstance(source_review, Mapping)
            else []
        )
        registry_components = {
            _text(item.get("asset_component")): dict(item)
            for item in ((registry_record or {}).get("rights_components") or [])
            if isinstance(item, Mapping) and _text(item.get("asset_component"))
        }
        source_alignment_ok = registry_record is not None and registry_contract_ok

        source_component_rows: list[dict[str, Any]] = []
        for component in components:
            asset_component = _text(component.get("asset_component"))
            registry_component = registry_components.get(asset_component)
            component_alignment_errors = _component_alignment_errors(
                component,
                registry_component,
            )
            if component_alignment_errors:
                source_alignment_ok = False
                alignment_errors.extend(component_alignment_errors)
            row = evaluate_component_permissions(
                dataset_id,
                component,
                source_license_verified=bool(
                    (registry_record or {}).get("license_verified") is True
                ),
                source_decisions=effective_source_decisions,
                review_contract_ok=review_ok,
                registry_alignment_ok=not component_alignment_errors,
            )
            component_rows.append(row)
            source_component_rows.append(row)

        source_rows.append({
            "dataset_id": dataset_id,
            "external_review_present": is_reviewed,
            "external_review_status": _text(
                source_review.get("review_status") if source_review else ""
            ),
            "registry_record_present": registry_record is not None,
            "registry_contract_ok": registry_contract_ok,
            "registry_alignment_ok": source_alignment_ok,
            "review_contract_ok": review_ok if is_reviewed else False,
            "decisions": effective_source_decisions,
            "highest_allowed_level": _highest_allowed_level(
                effective_source_decisions
            ),
            "component_count": len(source_component_rows),
            "reviewed_component_count": sum(
                1
                for item in source_component_rows
                if item["review_status"] == "reviewed"
            ),
            "pending_component_count": sum(
                1
                for item in source_component_rows
                if item["review_status"] != "reviewed"
            ),
            "fail_closed": True,
        })

    source_service_approval_count = sum(
        1
        for record in registry_records.values()
        if _complete_approval(record.get("service_exposure_approval"))
    )
    source_research_approval_count = sum(
        1
        for record in registry_records.values()
        if _complete_approval(record.get("internal_research_approval"))
    )
    component_service_approval_count = sum(
        1
        for row in component_rows
        if _complete_approval(
            row.get("raw_rights", {}).get("service_exposure_approval")
        )
    )
    component_research_approval_count = sum(
        1
        for row in component_rows
        if _complete_approval(
            row.get("raw_rights", {}).get("internal_research_approval")
        )
    )
    component_level_counts = {
        level: sum(
            1
            for row in component_rows
            if row["access_decisions"][level]["allowed"] is True
        )
        for level in ACCESS_LEVELS
    }
    reviewed_components = [
        row for row in component_rows if row["review_status"] == "reviewed"
    ]
    pending_components = [
        row for row in component_rows if row["review_status"] != "reviewed"
    ]
    source_level_counts = {
        level: sum(
            1
            for row in source_rows
            if row["decisions"][level]["allowed"] is True
        )
        for level in ACCESS_LEVELS
    }

    return {
        "schema_version": "mat-ai/phase3-permission-registry-view/v1",
        "generated_at": generated_at or _now(),
        "review_contract": {
            "schema_version": EXTERNAL_SOURCE_REVIEW_SCHEMA,
            **_source_review_summary(review_validation),
        },
        "registry_contract": {
            "schema_version": external_registry.get("schema_version"),
            "expected_schema_version": EXTERNAL_DATASET_REGISTRY_SCHEMA,
            "ok": registry_contract_ok,
            "registry_digest": external_registry.get("registry_digest"),
            "record_count": len(registry_records),
        },
        "policy": {
            "access_levels": list(ACCESS_LEVELS),
            "approval_required_fields": list(APPROVAL_FIELDS),
            "unknown_or_pending_permissions": "fail_closed",
            "local_audit_is_not_training_authorization": True,
            "component_rights_do_not_inherit_source_rights": True,
            "csv_or_numeric_records_are_not_image_truth": True,
            "production_or_external_requires_complete_service_exposure_approval": True,
            "permission_levels_modified": False,
        },
        "source_permission_matrix": source_rows,
        "component_permission_matrix": component_rows,
        "external_source_approval_audit": {
            "source_service_exposure_approval_count": source_service_approval_count,
            "source_internal_research_approval_count": source_research_approval_count,
            "component_service_exposure_approval_count": component_service_approval_count,
            "component_internal_research_approval_count": component_research_approval_count,
            "source_access_counts": source_level_counts,
            "component_access_counts": component_level_counts,
            "production_or_external_approved_components": [
                row["permission_id"]
                for row in component_rows
                if row["highest_allowed_level"] in {
                    "internal_production",
                    "external_exposure",
                }
            ],
            "approved_internal_research_components": [
                row["permission_id"]
                for row in component_rows
                if row["access_decisions"]["internal_research"]["allowed"] is True
            ],
            "reviewed_component_ids": [
                row["permission_id"] for row in reviewed_components
            ],
            "pending_component_ids": [
                row["permission_id"] for row in pending_components
            ],
            "registry_alignment_errors": alignment_errors,
        },
        "summary": {
            "required_external_source_count": len(REQUIRED_SOURCE_IDS),
            "registry_source_count": len(source_rows),
            "reviewed_external_source_count": sum(
                1 for row in source_rows if row["external_review_present"]
            ),
            "component_count": len(component_rows),
            "reviewed_component_count": len(reviewed_components),
            "pending_component_count": len(pending_components),
            "local_audit_only_component_count": component_level_counts["local_only"],
            "internal_research_allowed_component_count": component_level_counts[
                "internal_research"
            ],
            "internal_production_allowed_component_count": component_level_counts[
                "internal_production"
            ],
            "external_exposure_allowed_component_count": component_level_counts[
                "external_exposure"
            ],
            "registry_component_alignment_ok": not alignment_errors,
        },
    }


def summarize_split_governance(
    split_manifest: Mapping[str, Any],
    holdout_lock: Mapping[str, Any] | None = None,
    dataset_manifest: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Summarize group isolation and holdout-lock membership without writes."""
    splits = ("train", "val", "holdout")
    sample_ids = split_manifest.get("sample_ids_by_split")
    sample_ids = sample_ids if isinstance(sample_ids, Mapping) else {}
    group_ids = split_manifest.get("group_ids_by_split")
    group_ids = group_ids if isinstance(group_ids, Mapping) else {}

    def overlap_report(mapping: Mapping[str, Any]) -> dict[str, list[str]]:
        locations: dict[str, list[str]] = {}
        for split in splits:
            values = mapping.get(split) or []
            if not isinstance(values, list):
                continue
            for value in values:
                text = _text(value)
                if text:
                    locations.setdefault(text, []).append(split)
        return {
            value: sorted(set(parts))
            for value, parts in sorted(locations.items())
            if len(set(parts)) > 1
        }

    group_overlaps = overlap_report(group_ids)
    sample_overlaps = overlap_report(sample_ids)
    split_group_key = _text(split_manifest.get("group_key"))
    split_group_key_valid = split_group_key in SUPPORTED_GROUP_KEYS
    expected_split_holdout_samples = sorted(
        _text(value) for value in (sample_ids.get("holdout") or [])
    )
    expected_split_holdout_groups = sorted(
        _text(value) for value in (group_ids.get("holdout") or [])
    )

    lock_checks: dict[str, Any] = {
        "holdout_lock_present": isinstance(holdout_lock, Mapping),
        "locked_sample_ids_match_split": False,
        "locked_group_ids_match_split": False,
        "group_key_matches_split": False,
        "dataset_version_matches_split": False,
    }
    if isinstance(holdout_lock, Mapping):
        locked_samples = sorted(
            _text(value) for value in (holdout_lock.get("locked_sample_ids") or [])
        )
        locked_groups = sorted(
            _text(value) for value in (holdout_lock.get("locked_group_ids") or [])
        )
        lock_checks["locked_sample_ids_match_split"] = (
            locked_samples == expected_split_holdout_samples
        )
        lock_checks["locked_group_ids_match_split"] = (
            locked_groups == expected_split_holdout_groups
        )
        lock_checks["group_key_matches_split"] = (
            _text(holdout_lock.get("group_key")) == split_group_key
        )
        lock_checks["dataset_version_matches_split"] = (
            _text(holdout_lock.get("dataset_version"))
            == _text(split_manifest.get("dataset_version"))
        )
    if isinstance(dataset_manifest, Mapping):
        lock_checks["dataset_version_matches_dataset"] = (
            _text(dataset_manifest.get("dataset_version"))
            == _text(split_manifest.get("dataset_version"))
        )
    else:
        lock_checks["dataset_version_matches_dataset"] = False

    return {
        "group_key": split_group_key,
        "group_key_supported": split_group_key_valid,
        "group_overlaps": group_overlaps,
        "sample_overlaps": sample_overlaps,
        "cross_split_group_leakage_count": len(group_overlaps),
        "cross_split_sample_leakage_count": len(sample_overlaps),
        "group_isolation_ok": bool(
            split_group_key_valid and not group_overlaps and not sample_overlaps
        ),
        "holdout_lock_checks": lock_checks,
        "holdout_lock_consistent": all(
            bool(value) for value in lock_checks.values()
        ),
    }


def _json_digest_matches(
    payload: Mapping[str, Any] | None,
    digest_field: str,
) -> bool:
    if not isinstance(payload, Mapping):
        return False
    declared = payload.get(digest_field)
    content = dict(payload)
    content.pop(digest_field, None)
    return isinstance(declared, str) and declared == stable_sha256(content)


def audit_governance_dataset(
    dataset_dir: str | Path,
    *,
    data_root: str | Path | None = None,
) -> dict[str, Any]:
    """Audit an existing governance bundle and its Paper Group freeze."""
    directory = Path(dataset_dir).expanduser().resolve()
    dataset_manifest, dataset_error = _read_json_object(
        directory / "dataset_manifest.json"
    )
    split_manifest, split_error = _read_json_object(
        directory / "split_manifest.json"
    )
    holdout_lock, lock_error = _read_json_object(directory / "holdout_lock.json")
    duplicate_report, duplicate_error = _read_json_object(
        directory / "duplicate_report.json"
    )
    dataset_report, report_error = _read_json_object(
        directory / "dataset_report.json"
    )
    load_errors = [
        error
        for error in (
            dataset_error,
            split_error,
            lock_error,
            duplicate_error,
            report_error,
        )
        if error
    ]

    validation: dict[str, Any]
    if (directory / "dataset_manifest.json").is_file():
        try:
            raw_validation = validate_governance_dataset(
                directory,
                data_root=Path(data_root).expanduser().resolve()
                if data_root is not None
                else None,
            )
        except Exception as exc:  # pragma: no cover - defensive fail-closed path
            raw_validation = {
                "ok": False,
                "failure_count": 1,
                "warning_count": 0,
                "errors": [{
                    "code": "validator_exception",
                    "message": type(exc).__name__,
                }],
                "warnings": [],
                "checked": {},
            }
        validation = {
            "ok": raw_validation.get("ok") is True,
            "failure_count": int(raw_validation.get("failure_count") or 0),
            "warning_count": int(raw_validation.get("warning_count") or 0),
            "errors": deepcopy(raw_validation.get("errors") or []),
            "warnings": deepcopy(raw_validation.get("warnings") or []),
            "checked": deepcopy(raw_validation.get("checked") or {}),
        }
    else:
        validation = {
            "ok": False,
            "failure_count": 1,
            "warning_count": 0,
            "errors": [{
                "code": "dataset_manifest_missing",
                "message": "dataset_manifest.json is missing",
            }],
            "warnings": [],
            "checked": {},
        }

    actual_hashes = {
        name: sha256_file(directory / name) if (directory / name).is_file() else None
        for name in GOVERNANCE_FILES
    }
    binding_checks: list[dict[str, Any]] = []

    def add_binding(
        name: str,
        declared: Any,
        actual: Any,
        *,
        kind: str,
    ) -> None:
        binding_checks.append({
            "binding": name,
            "kind": kind,
            "declared": declared,
            "actual": actual,
            "ok": isinstance(declared, str) and declared == actual,
        })

    declared_manifest_hashes = (
        dataset_manifest.get("manifest_sha256", {})
        if isinstance(dataset_manifest, Mapping)
        else {}
    )
    declared_manifest_hashes = (
        declared_manifest_hashes
        if isinstance(declared_manifest_hashes, Mapping)
        else {}
    )
    file_binding_map = {
        "samples": "manifest.jsonl",
        "labels": "label_manifest.jsonl",
        "splits": "split_manifest.json",
        "holdout_lock": "holdout_lock.json",
        "duplicates": "duplicate_report.json",
    }
    for binding_name, filename in file_binding_map.items():
        add_binding(
            f"dataset_manifest.manifest_sha256.{binding_name}",
            declared_manifest_hashes.get(binding_name),
            actual_hashes.get(filename),
            kind="manifest_file_sha256",
        )

    split_declared_sha = next(
        (
            item.get("declared")
            for item in binding_checks
            if item["binding"] == "dataset_manifest.manifest_sha256.splits"
        ),
        None,
    )
    split_manifest_actual_sha = actual_hashes.get("split_manifest.json")
    sample_actual_sha = actual_hashes.get("manifest.jsonl")
    label_actual_sha = actual_hashes.get("label_manifest.jsonl")
    lock_actual_sha = actual_hashes.get("holdout_lock.json")
    if isinstance(split_manifest, Mapping):
        add_binding(
            "split_manifest.sample_manifest_sha256",
            split_manifest.get("sample_manifest_sha256"),
            sample_actual_sha,
            kind="cross_file_sha256",
        )
        add_binding(
            "split_manifest.label_manifest_sha256",
            split_manifest.get("label_manifest_sha256"),
            label_actual_sha,
            kind="cross_file_sha256",
        )
    if isinstance(holdout_lock, Mapping):
        add_binding(
            "holdout_lock.split_manifest_sha256",
            holdout_lock.get("split_manifest_sha256"),
            split_manifest_actual_sha,
            kind="cross_file_sha256",
        )
    if isinstance(dataset_manifest, Mapping) and isinstance(holdout_lock, Mapping):
        add_binding(
            "dataset_manifest.holdout_lock_digest",
            dataset_manifest.get("holdout_lock_digest"),
            holdout_lock.get("lock_digest"),
            kind="logical_digest",
        )

    dataset_digest_ok = _json_digest_matches(dataset_manifest, "dataset_digest")
    split_digest_ok = _json_digest_matches(
        split_manifest,
        "split_manifest_digest",
    )
    lock_digest_ok = _json_digest_matches(holdout_lock, "lock_digest")

    split_summary = summarize_split_governance(
        split_manifest if isinstance(split_manifest, Mapping) else {},
        holdout_lock if isinstance(holdout_lock, Mapping) else None,
        dataset_manifest if isinstance(dataset_manifest, Mapping) else None,
    )
    duplicate_policy = (
        duplicate_report.get("policy", {})
        if isinstance(duplicate_report, Mapping)
        else {}
    )
    duplicate_policy = duplicate_policy if isinstance(duplicate_policy, Mapping) else {}
    duplicate_counts = (
        duplicate_report.get("counts", {})
        if isinstance(duplicate_report, Mapping)
        else {}
    )
    duplicate_counts = duplicate_counts if isinstance(duplicate_counts, Mapping) else {}
    automatic_deletion = duplicate_policy.get("automatic_deletion")
    duplicate_policy_ok = automatic_deletion is False
    all_bindings_ok = bool(binding_checks) and all(
        item["ok"] for item in binding_checks
    )
    governance_bundle_valid = bool(
        validation["ok"]
        and dataset_digest_ok
        and split_digest_ok
        and lock_digest_ok
        and all_bindings_ok
        and split_summary["group_isolation_ok"]
        and split_summary["holdout_lock_consistent"]
        and duplicate_policy_ok
        and not load_errors
    )

    split_counts = (
        split_manifest.get("sample_counts", {})
        if isinstance(split_manifest, Mapping)
        else {}
    )
    group_counts = (
        split_manifest.get("group_counts", {})
        if isinstance(split_manifest, Mapping)
        else {}
    )
    dataset_summary = {
        "schema_version": dataset_manifest.get("schema_version")
        if isinstance(dataset_manifest, Mapping)
        else None,
        "dataset_version": dataset_manifest.get("dataset_version")
        if isinstance(dataset_manifest, Mapping)
        else None,
        "source": dataset_manifest.get("source")
        if isinstance(dataset_manifest, Mapping)
        else None,
        "source_version": dataset_manifest.get("source_version")
        if isinstance(dataset_manifest, Mapping)
        else None,
        "sample_count": dataset_manifest.get("sample_count")
        if isinstance(dataset_manifest, Mapping)
        else None,
        "curve_count": dataset_manifest.get("curve_count")
        if isinstance(dataset_manifest, Mapping)
        else None,
        "split_counts": deepcopy(split_counts),
        "group_counts": deepcopy(group_counts),
        "sample_manifest_rows": validation["checked"].get("samples"),
        "holdout_locked": dataset_manifest.get("holdout_locked")
        if isinstance(dataset_manifest, Mapping)
        else None,
        "holdout_group_count": dataset_manifest.get("holdout_group_count")
        if isinstance(dataset_manifest, Mapping)
        else None,
        "publication_eligible": dataset_manifest.get("publication_eligible")
        if isinstance(dataset_manifest, Mapping)
        else None,
        "dataset_digest": dataset_manifest.get("dataset_digest")
        if isinstance(dataset_manifest, Mapping)
        else None,
        "holdout_lock_digest": holdout_lock.get("lock_digest")
        if isinstance(holdout_lock, Mapping)
        else None,
        "dataset_report_digest_bound": (
            isinstance(dataset_report, Mapping)
            and dataset_report.get("dataset_digest")
            == (dataset_manifest or {}).get("dataset_digest")
        ),
    }
    return {
        "schema_version": "mat-ai/phase3-governance-dataset-audit/v1",
        "dataset_dir": directory.name,
        "governance_bundle_valid": governance_bundle_valid,
        "freeze_state": (
            "verified_existing_governance_bundle"
            if governance_bundle_valid
            else "requires_review"
        ),
        "dataset": dataset_summary,
        "paper_group_governance": {
            **split_summary,
            "duplicate_policy": deepcopy(dict(duplicate_policy)),
            "duplicate_counts": deepcopy(dict(duplicate_counts)),
            "automatic_duplicate_deletion": automatic_deletion,
            "duplicate_policy_ok": duplicate_policy_ok,
        },
        "digest_verification": {
            "dataset_digest_ok": dataset_digest_ok,
            "split_manifest_digest_ok": split_digest_ok,
            "holdout_lock_digest_ok": lock_digest_ok,
            "binding_checks": binding_checks,
            "all_bindings_ok": all_bindings_ok,
            "actual_file_hashes": actual_hashes,
        },
        "validation_report": validation,
        "load_errors": load_errors,
        "storage_policy": {
            "read_only": True,
            "new_dataset_store_created": False,
            "historical_files_modified": False,
            "holdout_unlocked_or_rerun": False,
        },
    }


def _safe_project_file(
    root: Path,
    relative: Any,
) -> tuple[Path | None, str | None]:
    value = _text(relative)
    if not value:
        return None, "missing_path"
    relative_path = Path(value)
    if relative_path.is_absolute() or ".." in relative_path.parts:
        return None, "unsafe_relative_path"
    path = (root / relative_path).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError:
        return None, "unsafe_relative_path"
    return path, None


def _verify_contract_refs(
    project_root: Path,
    refs: Any,
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    errors: list[str] = []
    for item in (refs or []):
        if not isinstance(item, Mapping):
            errors.append("invalid_contract_ref")
            continue
        path, path_error = _safe_project_file(project_root, item.get("path"))
        if path_error or path is None:
            errors.append(f"{path_error}:{item.get('path')}")
            checks.append({
                "path": item.get("path"),
                "exists": False,
                "sha256_matches": False,
                "error": path_error,
            })
            continue
        exists = path.is_file()
        actual = sha256_file(path) if exists else None
        expected = item.get("sha256")
        matches = bool(exists and isinstance(expected, str) and actual == expected)
        checks.append({
            "path": item.get("path"),
            "exists": exists,
            "sha256_matches": matches,
            "bytes": path.stat().st_size if exists else None,
        })
        if not matches:
            errors.append(f"contract_ref_hash_mismatch:{item.get('path')}")
    return {
        "ok": bool(checks) and not errors,
        "checked_count": len(checks),
        "checks": checks,
        "errors": errors,
    }


def audit_frozen_benchmark(
    benchmark_dir: str | Path,
    *,
    project_root: str | Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Verify an existing frozen benchmark without changing G7 or science state."""
    root = Path(project_root).expanduser().resolve()
    directory = Path(benchmark_dir).expanduser().resolve()
    freeze, freeze_error = _read_json_object(directory / "freeze.json")
    manifest, manifest_error = _read_json_object(directory / "manifest.json")
    split_manifest, split_error = _read_json_object(
        directory / "split_manifest.json"
    )
    source_license, license_error = _read_json_object(
        directory / "source_and_license.json"
    )

    try:
        from matcurvs_patch.model_optimization.reference_benchmarks import (
            validate_frozen_benchmark,
        )

        validation = validate_frozen_benchmark(
            directory,
            project_root=root,
        )
    except Exception as exc:  # pragma: no cover - defensive fail-closed path
        validation = {
            "ok": False,
            "errors": [f"freeze_validator_exception:{type(exc).__name__}"],
            "checked_files": 0,
            "external_bindings_checked": 0,
            "freeze_sha256": None,
            "freeze_root_digest": None,
            "historical_holdout_reused": None,
        }

    contract_refs = _verify_contract_refs(
        root,
        (source_license or {}).get("human_gold_contract_refs"),
    )
    synthetic_split = (
        ((split_manifest or {}).get("synthetic") or {})
        if isinstance(split_manifest, Mapping)
        else {}
    )
    cross_split = (
        synthetic_split.get("cross_split_leakage")
        if isinstance(synthetic_split, Mapping)
        else {}
    )
    cross_split_ok = bool(
        isinstance(cross_split, Mapping)
        and cross_split
        and all(
            isinstance(value, int)
            and not isinstance(value, bool)
            and value == 0
            for value in cross_split.values()
        )
    )
    historical_holdout = (
        (split_manifest or {}).get("historical_round2_holdout", {})
        if isinstance(split_manifest, Mapping)
        else {}
    )
    historical_holdout = (
        historical_holdout if isinstance(historical_holdout, Mapping) else {}
    )
    historical_holdout_ok = bool(
        historical_holdout.get("allowed") is False
        and historical_holdout.get("reused") is False
    )
    external_split = (
        (split_manifest or {}).get("external_reference", {})
        if isinstance(split_manifest, Mapping)
        else {}
    )
    real_world_split = (
        (split_manifest or {}).get("real_world_consistency", {})
        if isinstance(split_manifest, Mapping)
        else {}
    )
    g7_policy = (
        manifest.get("g7_policy")
        if isinstance(manifest, Mapping)
        else None
    )
    manifest_flags_ok = bool(
        isinstance(manifest, Mapping)
        and isinstance(g7_policy, Mapping)
        and g7_policy.get("g7_ready") is False
        and manifest.get("historical_round2_holdout_reused") is False
        and manifest.get("scientifically_verified") is False
        and manifest.get("release_ready") is False
    )
    source_license_ok = bool(
        isinstance(source_license, Mapping)
        and source_license.get("human_gold_contracts_preserved") is True
        and source_license.get("historical_holdout_reused") is False
        and contract_refs["ok"]
    )
    load_errors = [
        error
        for error in (
            freeze_error,
            manifest_error,
            split_error,
            license_error,
        )
        if error
    ]
    benchmark_valid = bool(
        validation.get("ok") is True
        and not load_errors
        and cross_split_ok
        and historical_holdout_ok
        and manifest_flags_ok
        and source_license_ok
    )

    return {
        "schema_version": "mat-ai/phase3-frozen-benchmark-audit/v1",
        "benchmark_dir": directory.name,
        "benchmark_id": (manifest or {}).get("benchmark_id"),
        "benchmark_version": (manifest or {}).get("benchmark_version"),
        "freeze_schema_version": (freeze or {}).get("schema_version"),
        "frozen_at": (freeze or {}).get("frozen_at"),
        "freeze_verified": benchmark_valid,
        "freeze_state": (
            "verified_existing_frozen_benchmark"
            if benchmark_valid
            else "requires_review"
        ),
        "freeze": {
            "file_count": (freeze or {}).get("file_count"),
            "external_binding_count": (freeze or {}).get("external_binding_count"),
            "root_digest": (freeze or {}).get("root_digest"),
            "freeze_sha256": validation.get("freeze_sha256"),
            "historical_holdout_reused": (freeze or {}).get(
                "historical_holdout_reused"
            ),
        },
        "validation": {
            "ok": validation.get("ok") is True,
            "errors": list(validation.get("errors") or []),
            "checked_files": validation.get("checked_files", 0),
            "external_bindings_checked": validation.get(
                "external_bindings_checked",
                0,
            ),
        },
        "split_governance": {
            "group_keys": deepcopy((split_manifest or {}).get("group_keys") or []),
            "cross_split_leakage": deepcopy(dict(cross_split))
            if isinstance(cross_split, Mapping)
            else {},
            "cross_split_leakage_zero": cross_split_ok,
            "historical_round2_holdout_allowed": historical_holdout.get("allowed"),
            "historical_round2_holdout_reused": historical_holdout.get("reused"),
            "historical_holdout_boundary_ok": historical_holdout_ok,
            "external_reference_split": external_split.get("split")
            if isinstance(external_split, Mapping)
            else None,
            "real_world_consistency_split": real_world_split.get("split")
            if isinstance(real_world_split, Mapping)
            else None,
            "real_world_consistency_sample_count": real_world_split.get(
                "sample_count"
            )
            if isinstance(real_world_split, Mapping)
            else None,
        },
        "source_and_license": {
            "human_gold_contracts_preserved": (source_license or {}).get(
                "human_gold_contracts_preserved"
            ),
            "historical_holdout_reused": (source_license or {}).get(
                "historical_holdout_reused"
            ),
            "source_and_license_ok": source_license_ok,
            "contract_refs": contract_refs,
        },
        "epistemic_boundaries": {
            "g7_ready": False,
            "scientifically_verified": False,
            "release_ready": False,
            "benchmark_build_is_not_scientific_validation": True,
        },
        "load_errors": load_errors,
        "storage_policy": {
            "read_only": True,
            "historical_files_modified": False,
            "benchmark_refrozen": False,
        },
    }


def build_phase3_governance_view(
    project_root: str | Path = PROJECT_ROOT,
    *,
    reviews_path: str | Path | None = None,
    registry_path: str | Path | None = None,
    governance_dir: str | Path | None = None,
    benchmark_dir: str | Path | None = None,
    local_audit_policy: Any | None = None,
    generated_at: str | None = None,
) -> dict[str, Any]:
    """Build the complete read-only Phase 3 governance view."""
    root = Path(project_root).expanduser().resolve()
    reviews_file = (
        Path(reviews_path).expanduser().resolve()
        if reviews_path is not None
        else root / DEFAULT_REVIEWS_REL
    )
    registry_file = (
        Path(registry_path).expanduser().resolve()
        if registry_path is not None
        else root / DEFAULT_REGISTRY_REL
    )
    governance_directory = (
        Path(governance_dir).expanduser().resolve()
        if governance_dir is not None
        else root / DEFAULT_GOVERNANCE_REL
    )
    benchmark_directory = (
        Path(benchmark_dir).expanduser().resolve()
        if benchmark_dir is not None
        else root / DEFAULT_BENCHMARK_REL
    )
    timestamp = generated_at or _now()

    reviews, reviews_error = _read_json_object(reviews_file)
    registry, registry_error = _read_json_object(registry_file)
    local_policy_error: str | None = None
    if local_audit_policy is None and registry_file.is_file():
        try:
            from materials_data_service.access import (
                ExternalSourceAccessPolicy,
            )
            from materials_data_service.contracts import LOCAL_AUDIT_ACCESS_MODE

            local_audit_policy = ExternalSourceAccessPolicy(
                registry_path=registry_file,
                project_root=root,
                access_mode=LOCAL_AUDIT_ACCESS_MODE,
            )
        except Exception as exc:
            local_policy_error = type(exc).__name__

    input_errors = [
        error
        for error in (
            reviews_error,
            registry_error,
            f"local_policy_error:{local_policy_error}" if local_policy_error else None,
        )
        if error
    ]
    permission_view = build_permission_registry_view(
        reviews or {},
        registry or {},
        local_audit_policy=local_audit_policy,
        generated_at=timestamp,
    )
    governance_audit = audit_governance_dataset(governance_directory)
    benchmark_audit = audit_frozen_benchmark(
        benchmark_directory,
        project_root=root,
    )
    fingerprints = input_fingerprints(root)
    missing_inputs = [
        item["path"] for item in fingerprints if item["exists"] is not True
    ]
    input_manifest_digest = stable_sha256([
        {"path": item["path"], "sha256": item["sha256"]}
        for item in fingerprints
    ])

    version_bindings = {
        "external_source_review_schema": (reviews or {}).get("schema_version"),
        "external_dataset_registry_schema": (registry or {}).get("schema_version"),
        "external_dataset_registry_digest": (registry or {}).get("registry_digest"),
        "governance_dataset_version": governance_audit["dataset"].get(
            "dataset_version"
        ),
        "governance_dataset_digest": governance_audit["dataset"].get(
            "dataset_digest"
        ),
        "holdout_lock_digest": governance_audit["dataset"].get(
            "holdout_lock_digest"
        ),
        "benchmark_id": benchmark_audit.get("benchmark_id"),
        "benchmark_version": benchmark_audit.get("benchmark_version"),
        "benchmark_freeze_sha256": benchmark_audit["freeze"].get(
            "freeze_sha256"
        ),
        "benchmark_root_digest": benchmark_audit["freeze"].get("root_digest"),
    }
    version_and_freeze = {
        "schema_version": "mat-ai/phase3-version-and-freeze-governance/v1",
        "generated_at": timestamp,
        "input_fingerprints": fingerprints,
        "input_manifest_digest": input_manifest_digest,
        "missing_inputs": missing_inputs,
        "version_bindings": version_bindings,
        "governance_dataset_audit": governance_audit,
        "independent_reference_benchmark_audit": benchmark_audit,
        "change_audit_policy": {
            "algorithm": "sha256",
            "immutable_freeze_policy": True,
            "silent_overwrite_allowed": False,
            "change_requires_new_version": True,
            "historical_artifacts_preserved": True,
            "phase3_mutates_inputs": False,
            "holdout_unlock_or_rerun_allowed": False,
            "formal_release_manifest_authorized": False,
        },
        "change_detection": {
            "input_integrity_ok": not missing_inputs,
            "governance_bundle_valid": governance_audit[
                "governance_bundle_valid"
            ],
            "frozen_benchmark_valid": benchmark_audit["freeze_verified"],
            "declared_digest_mismatches": [
                item["binding"]
                for item in governance_audit["digest_verification"][
                    "binding_checks"
                ]
                if item["ok"] is not True
            ]
            + list(benchmark_audit["validation"].get("errors") or []),
            "historical_files_modified_by_phase3": False,
        },
    }

    pending_component_ids = permission_view["external_source_approval_audit"][
        "pending_component_ids"
    ]
    unresolved_items = [
        (
            "Component-level internal research, production, and external-exposure "
            "approvals remain absent; approvals are fail-closed."
        ),
        (
            f"{len(pending_component_ids)} external asset components remain pending "
            "review and are not eligible for training, evaluation, production, or exposure."
        ),
        (
            "Starrydata2 CSV/numeric records do not establish paper-image or "
            "image-level human truth; JARVIS component rights remain isolated."
        ),
        (
            "The independent-reference benchmark has no materialized real-world "
            "consistency layer and G7 remains open."
        ),
        (
            "No new external data, model weights, training run, live service, "
            "or formal release manifest was created in Phase 3."
        ),
        (
            "Phase 3 verifies existing frozen artifacts only; it does not create "
            "a new dataset version or authorize model promotion."
        ),
    ]
    summary = {
        "external_registry_source_count": permission_view["summary"][
            "registry_source_count"
        ],
        "reviewed_external_source_count": permission_view["summary"][
            "reviewed_external_source_count"
        ],
        "component_count": permission_view["summary"]["component_count"],
        "reviewed_component_count": permission_view["summary"][
            "reviewed_component_count"
        ],
        "pending_component_count": permission_view["summary"][
            "pending_component_count"
        ],
        "local_audit_only_component_count": permission_view["summary"][
            "local_audit_only_component_count"
        ],
        "internal_research_allowed_component_count": permission_view["summary"][
            "internal_research_allowed_component_count"
        ],
        "internal_production_allowed_component_count": permission_view["summary"][
            "internal_production_allowed_component_count"
        ],
        "external_exposure_allowed_component_count": permission_view["summary"][
            "external_exposure_allowed_component_count"
        ],
        "governance_sample_count": governance_audit["dataset"].get(
            "sample_count"
        ),
        "governance_group_leakage_count": governance_audit[
            "paper_group_governance"
        ]["cross_split_group_leakage_count"],
        "governance_bundle_valid": governance_audit[
            "governance_bundle_valid"
        ],
        "benchmark_file_count": benchmark_audit["freeze"].get("file_count"),
        "benchmark_external_binding_count": benchmark_audit["freeze"].get(
            "external_binding_count"
        ),
        "benchmark_freeze_valid": benchmark_audit["freeze_verified"],
        "historical_round2_holdout_reused": benchmark_audit[
            "split_governance"
        ].get("historical_round2_holdout_reused"),
    }

    return {
        "schema_version": PHASE3_VIEW_SCHEMA,
        "generated_at": timestamp,
        "roadmap_version": "1.0",
        "phase": "Phase 3",
        "read_only": True,
        "policy": {
            "fail_closed_on_missing_or_unknown_permission": True,
            "component_permissions_do_not_inherit": True,
            "paper_group_must_not_cross_train_validation_holdout": True,
            "holdout_lock_is_immutable": True,
            "numeric_or_csv_data_is_not_image_truth": True,
            "production_or_exposure_requires_complete_approval": True,
            "approval_required_fields": list(APPROVAL_FIELDS),
            "storage_policy": {
                "logical_projection_only": True,
                "second_permission_registry_created": False,
                "second_dataset_store_created": False,
                "existing_stores_preserved": True,
                "access_levels_modified": False,
            },
        },
        "provenance_policy": {
            "required_chain": [
                "source",
                "asset_component",
                "dataset_version",
                "paper_group",
                "sample",
                "label",
                "split",
                "holdout_lock",
            ],
            "required_bindings": [
                "source_review_evidence_ids",
                "dataset_digest",
                "manifest_file_sha256",
                "split_manifest_sha256",
                "holdout_lock_digest",
                "paper_group_key",
            ],
            "rules": [
                "Every dataset record must preserve source and version binding.",
                "Duplicate groups are retained for review; no automatic deletion is allowed.",
                "A paper group cannot cross train, validation, or holdout splits.",
                "A holdout lock must match the split manifest and be hash-bound.",
                "CSV, numeric, proxy, model, and pseudolabel records are not image-level human truth.",
                "Missing or unknown rights remain fail-closed.",
            ],
        },
        "input_load_errors": input_errors,
        "permission_registry_view": permission_view,
        "version_and_freeze_governance": version_and_freeze,
        "fail_closed_summary": {
            "enabled": True,
            "unknown_permission_behavior": (
                "deny_internal_research_internal_production_external_exposure"
            ),
            "component_count": permission_view["summary"]["component_count"],
            "pending_component_count": permission_view["summary"][
                "pending_component_count"
            ],
            "local_audit_only_component_count": permission_view["summary"][
                "local_audit_only_component_count"
            ],
            "internal_research_allowed_component_count": permission_view["summary"][
                "internal_research_allowed_component_count"
            ],
            "internal_production_allowed_component_count": permission_view["summary"][
                "internal_production_allowed_component_count"
            ],
            "external_exposure_allowed_component_count": permission_view["summary"][
                "external_exposure_allowed_component_count"
            ],
            "permission_levels_modified": False,
        },
        "summary": summary,
        "unresolved_items": unresolved_items,
    }


__all__ = [
    "BENCHMARK_FILES",
    "DEFAULT_BENCHMARK_REL",
    "DEFAULT_GOVERNANCE_REL",
    "DEFAULT_REGISTRY_REL",
    "DEFAULT_REVIEWS_REL",
    "EVIDENCE_CEILINGS",
    "GOVERNANCE_FILES",
    "PHASE3_INPUT_FILES",
    "PHASE3_VIEW_SCHEMA",
    "audit_frozen_benchmark",
    "audit_governance_dataset",
    "build_permission_registry_view",
    "build_phase3_governance_view",
    "evaluate_component_permissions",
    "input_fingerprints",
    "summarize_split_governance",
]
