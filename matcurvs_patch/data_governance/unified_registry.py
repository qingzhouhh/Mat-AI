"""Read-only cross-project registry contract and fail-closed permission view.

The existing domain stores remain authoritative. This module defines shared
entity references, graph invariants and permission evaluation over existing
registry records; it does not copy, persist or rewrite source data.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from copy import deepcopy
from datetime import datetime, timezone
from typing import Any


SCHEMA_VERSION = "mat-ai/unified-registry-contract/v1"
ENTITY_KINDS = ("material", "structure", "paper", "figure", "panel", "curve")
ACCESS_LEVELS = (
    "local_only",
    "internal_research",
    "internal_production",
    "external_exposure",
)
APPROVAL_FIELDS = ("approver", "timestamp", "scope", "evidence_id")

REQUIRED_ENTITY_FIELDS: dict[str, tuple[str, ...]] = {
    "material": (
        "entity_id",
        "source_id",
        "source_record_id",
        "formula",
        "chemical_system",
        "source_permission_ref",
        "provenance_refs",
    ),
    "structure": (
        "entity_id",
        "material_id",
        "source_id",
        "structure_id",
        "structure_sha256",
        "match_status",
        "source_permission_ref",
        "provenance_refs",
    ),
    "paper": (
        "entity_id",
        "source_id",
        "paper_id",
        "source_permission_ref",
        "provenance_refs",
    ),
    "figure": (
        "entity_id",
        "paper_id",
        "figure_id",
        "source_permission_ref",
        "provenance_refs",
    ),
    "panel": (
        "entity_id",
        "figure_id",
        "panel_id",
        "source_permission_ref",
        "provenance_refs",
    ),
    "curve": (
        "entity_id",
        "panel_id",
        "curve_id",
        "coordinate_space",
        "x_unit",
        "y_unit",
        "source_permission_ref",
        "provenance_refs",
    ),
}

_PARENT_FIELD = {
    "structure": ("material_id", "material"),
    "figure": ("paper_id", "paper"),
    "panel": ("figure_id", "figure"),
    "curve": ("panel_id", "panel"),
}
_NON_HUMAN_TRUTH_ORIGINS = frozenset({
    "starrydata2_csv",
    "csv_numeric_reference",
    "model_prediction",
    "pseudolabel",
    "rule_generated",
})


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace(
        "+00:00", "Z"
    )


def _nonempty(value: Any) -> bool:
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, tuple, set, dict)):
        return bool(value)
    return value is not None


def _approval_valid(value: Any) -> bool:
    return isinstance(value, Mapping) and all(
        _nonempty(value.get(field)) for field in APPROVAL_FIELDS
    )


def contract() -> dict[str, Any]:
    """Return the stable logical contract without copying any source store."""
    return {
        "schema_version": SCHEMA_VERSION,
        "entity_kinds": list(ENTITY_KINDS),
        "access_levels": list(ACCESS_LEVELS),
        "required_entity_fields": {
            kind: list(fields) for kind, fields in REQUIRED_ENTITY_FIELDS.items()
        },
        "links": {
            "structure.material_id": "material.entity_id",
            "figure.paper_id": "paper.entity_id",
            "panel.figure_id": "figure.entity_id",
            "curve.panel_id": "panel.entity_id",
        },
        "invariants": [
            "entity_id must be globally unique within one logical view",
            "every entity must bind to an existing source_permission_ref",
            "structure identity cannot be inferred from formula alone",
            "CSV/model/rule/pseudolabel origin cannot be labelled human image truth",
            "approval records missing approver, timestamp, scope or evidence_id are rejected",
        ],
        "storage_policy": {
            "read_only_logical_view": True,
            "duplicates_existing_domain_store": False,
            "authoritative_stores_preserved": True,
        },
    }


def validate_entity_ref(record: Mapping[str, Any]) -> list[str]:
    """Validate one logical entity reference without mutating source records."""
    errors: list[str] = []
    if not isinstance(record, Mapping):
        return ["entity record must be an object"]
    kind = str(record.get("kind") or "")
    if kind not in REQUIRED_ENTITY_FIELDS:
        return [f"unsupported_entity_kind:{kind or 'missing'}"]
    for field in REQUIRED_ENTITY_FIELDS[kind]:
        if not _nonempty(record.get(field)):
            errors.append(f"missing_required_field:{field}")
    if kind == "structure":
        match_status = str(record.get("match_status") or "")
        if match_status == "verified" and not _nonempty(record.get("structure_sha256")):
            errors.append("verified_structure_requires_sha256")
    if kind == "curve":
        coordinate_space = str(record.get("coordinate_space") or "")
        if coordinate_space not in {
            "pixel",
            "normalized_manual",
            "x_real_y_pixel",
            "real",
            "x_real_y_real",
        }:
            errors.append("invalid_coordinate_space")
        truth_tier = str(record.get("truth_tier") or "")
        label_origin = str(record.get("label_origin") or "")
        if (
            truth_tier in {"human_gold", "image_level_human_truth"}
            and label_origin in _NON_HUMAN_TRUTH_ORIGINS
        ):
            errors.append("derived_or_proxy_label_cannot_claim_human_truth")
    return errors


def validate_logical_graph(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Check uniqueness and parent links for one complete logical view."""
    errors: list[str] = []
    entities: dict[str, dict[str, Any]] = {}
    for index, record in enumerate(records):
        record_errors = validate_entity_ref(record)
        if record_errors:
            errors.extend(f"entity[{index}]:{item}" for item in record_errors)
            continue
        entity_id = str(record["entity_id"])
        if entity_id in entities:
            errors.append(f"duplicate_entity_id:{entity_id}")
            continue
        entities[entity_id] = dict(record)

    for entity_id, record in entities.items():
        kind = str(record["kind"])
        link = _PARENT_FIELD.get(kind)
        if link is None:
            continue
        field, parent_kind = link
        parent_id = str(record[field])
        parent = entities.get(parent_id)
        if parent is None:
            errors.append(f"unresolved_parent:{entity_id}:{parent_id}")
        elif str(parent.get("kind") or "") != parent_kind:
            errors.append(
                f"parent_kind_mismatch:{entity_id}:{parent_kind}:{parent.get('kind')}"
            )
    return {
        "ok": not errors,
        "entity_count": len(entities),
        "errors": errors,
    }


def permission_decision(record: Mapping[str, Any], access_level: str) -> dict[str, Any]:
    """Evaluate one access level with fail-closed approval checks.

    The function reports a decision only; it never changes source permissions.
    A production/external decision requires a complete service exposure
    approval in addition to license verification and any explicit source flag.
    """
    if access_level not in ACCESS_LEVELS:
        return {
            "access_level": access_level,
            "allowed": False,
            "reason": "unknown_access_level",
            "evidence_refs": [],
        }
    if not isinstance(record, Mapping):
        return {
            "access_level": access_level,
            "allowed": False,
            "reason": "permission_record_missing",
            "evidence_refs": [],
        }
    evidence = record.get("evidence_refs") or []
    evidence_refs = [
        str(item) for item in evidence
        if isinstance(item, str) and item.strip()
    ]
    license_verified = record.get("license_verified") is True
    service_approval = record.get("service_exposure_approval")

    if access_level == "local_only":
        allowed = record.get("local_audit_allowed") is True and bool(evidence_refs)
        return {
            "access_level": access_level,
            "allowed": allowed,
            "reason": "allowed_local_audit" if allowed else "local_audit_not_verified",
            "evidence_refs": evidence_refs,
        }

    if access_level == "internal_research":
        research_approval = record.get("internal_research_approval")
        allowed = (
            license_verified
            and record.get("research_use_allowed") is True
            and _approval_valid(research_approval)
            and bool(evidence_refs)
        )
        reason = "allowed_internal_research" if allowed else (
            "internal_research_approval_incomplete"
        )
        return {
            "access_level": access_level,
            "allowed": allowed,
            "reason": reason,
            "evidence_refs": evidence_refs,
        }

    explicit_flag = (
        record.get("production_allowed") is True
        if access_level == "internal_production"
        else record.get("external_exposure_allowed") is True
    )
    approval_ok = _approval_valid(service_approval)
    if not license_verified:
        reason = "license_review_required"
    elif not approval_ok:
        reason = "service_exposure_approval_incomplete"
    elif not explicit_flag:
        reason = f"{access_level}_not_approved"
    else:
        reason = f"allowed_{access_level}"
    allowed = license_verified and approval_ok and explicit_flag and bool(evidence_refs)
    return {
        "access_level": access_level,
        "allowed": allowed,
        "reason": reason,
        "evidence_refs": evidence_refs,
    }


def build_permission_view(
    external_registry: Mapping[str, Any],
    *,
    local_audit_policy: Any | None = None,
    generated_at: str | None = None,
) -> dict[str, Any]:
    """Project existing registry records into four fail-closed access levels."""
    raw_records = external_registry.get("records")
    records = raw_records if isinstance(raw_records, list) else []
    sources: list[dict[str, Any]] = []
    for raw in records:
        if not isinstance(raw, Mapping) or not raw.get("dataset_id"):
            continue
        dataset_id = str(raw["dataset_id"])
        local_allowed = False
        if local_audit_policy is not None:
            try:
                local_allowed = bool(local_audit_policy.decide(dataset_id).allowed)
            except Exception:
                local_allowed = False
        service_approval = raw.get("service_exposure_approval")
        research_approval = raw.get("internal_research_approval")
        normalized = {
            "dataset_id": dataset_id,
            "license_verified": raw.get("license_verified") is True,
            # A boolean in the data registry is not enough. The decision
            # function below still requires service_exposure_approval.
            "production_allowed": raw.get("internal_production_allowed") is True,
            "external_exposure_allowed": raw.get("external_exposure_allowed") is True,
            "research_use_allowed": raw.get("training_allowed") == "allowed",
            "local_audit_allowed": local_allowed,
            "service_exposure_approval": deepcopy(service_approval)
            if isinstance(service_approval, Mapping)
            else None,
            "internal_research_approval": deepcopy(research_approval)
            if isinstance(research_approval, Mapping)
            else None,
            "evidence_refs": [
                "data/external/registry/stage9_2_3_external_dataset_registry.json"
            ],
        }
        decisions = {
            level: permission_decision(normalized, level)
            for level in ACCESS_LEVELS
        }
        sources.append({
            "dataset_id": dataset_id,
            "decisions": decisions,
            "highest_allowed_level": next(
                (
                    level
                    for level in reversed(ACCESS_LEVELS)
                    if decisions[level]["allowed"]
                ),
                None,
            ),
        })

    return {
        "schema_version": "mat-ai/unified-permission-view/v1",
        "generated_at": generated_at or _now(),
        "policy": {
            "access_levels": list(ACCESS_LEVELS),
            "fail_closed_on_missing_evidence": True,
            "service_exposure_approval_requires": list(APPROVAL_FIELDS),
            "permission_levels_modified": False,
        },
        "manual_approval_break_glass": None,
        "summary": {
            "source_count": len(sources),
            "internal_research_allowed_count": sum(
                1 for item in sources
                if item["decisions"]["internal_research"]["allowed"]
            ),
            "internal_production_allowed_count": sum(
                1 for item in sources
                if item["decisions"]["internal_production"]["allowed"]
            ),
            "external_exposure_allowed_count": sum(
                1 for item in sources
                if item["decisions"]["external_exposure"]["allowed"]
            ),
        },
        "sources": sources,
    }


def merge_logical_view(
    *,
    material_refs: Iterable[Mapping[str, Any]] = (),
    structure_refs: Iterable[Mapping[str, Any]] = (),
    paper_refs: Iterable[Mapping[str, Any]] = (),
    figure_refs: Iterable[Mapping[str, Any]] = (),
    panel_refs: Iterable[Mapping[str, Any]] = (),
    curve_refs: Iterable[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Assemble a transient logical view; callers retain domain ownership."""
    groups = {
        "material": material_refs,
        "structure": structure_refs,
        "paper": paper_refs,
        "figure": figure_refs,
        "panel": panel_refs,
        "curve": curve_refs,
    }
    records: list[dict[str, Any]] = []
    for kind, values in groups.items():
        for value in values:
            if isinstance(value, Mapping):
                records.append({**dict(value), "kind": kind})
    validation = validate_logical_graph(records)
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": _now(),
        "read_only": True,
        "validation": validation,
        "records": records if validation["ok"] else [],
    }


__all__ = [
    "ACCESS_LEVELS",
    "APPROVAL_FIELDS",
    "ENTITY_KINDS",
    "REQUIRED_ENTITY_FIELDS",
    "SCHEMA_VERSION",
    "build_permission_view",
    "contract",
    "merge_logical_view",
    "permission_decision",
    "validate_entity_ref",
    "validate_logical_graph",
]
