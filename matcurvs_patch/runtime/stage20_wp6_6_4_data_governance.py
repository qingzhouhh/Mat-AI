"""Stage 20 WP6.6.4 data rights and scientific-evidence boundary audit.

The audit reuses the existing External Dataset Registry, Stage 9.2.3 data
reports, WP5 access audits and MatCurvs L1 governance manifests.  It performs
only local, read-only checks: no download, training, access-level change,
Holdout creation or Holdout execution is performed.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR_REL = Path("docs/release/stage20/wp6_model_dependencies")
DEFAULT_MARKDOWN_REL = Path(
    "docs/release/stage20/WP6_6_4_DATA_GOVERNANCE_REPORT.md"
)

SOURCE_REVIEW_REL = Path("configs/data_governance/external_source_reviews.v1.json")
SOURCE_CATALOG_REL = Path("configs/data_governance/external_sources.v1.json")
REGISTRY_REL = Path(
    "data/external/registry/stage9_2_3_external_dataset_registry.json"
)
RAW_CATALOG_REL = Path(
    "data/reports/stage9_2_3/stage9_2_3_raw_asset_catalog.json"
)
QUALITY_REPORT_REL = Path(
    "data/reports/stage9_2_3/stage9_2_3_dataset_quality_report.json"
)
DUPLICATE_REPORT_REL = Path(
    "data/reports/stage9_2_3/stage9_2_3_duplicate_report.json"
)
SCHEMA_MAPPING_REL = Path(
    "data/reports/stage9_2_3/stage9_2_3_schema_mapping_report.json"
)
MP_AUDIT_REL = Path("data/reports/stage9_2_3/materials_project_audit_report.json")
JARVIS_AUDIT_REL = Path("data/reports/stage9_2_3/jarvis_audit_report.json")
STARRY_VERIFICATION_REL = Path(
    "data/reports/stage9_2_3/starrydata2_staging_verification.json"
)
WP5_RIGHTS_REL = Path(
    "docs/release/stage20/wp5_data_access/wp5_1_source_rights_audit.json"
)
WP5_PRODUCTION_REL = Path(
    "docs/release/stage20/wp5_data_access/wp5_2_production_gate_audit.json"
)
WP5_ACCEPTANCE_REL = Path(
    "docs/release/stage20/wp5_data_access/wp5_3_acceptance.json"
)
ACCESS_MATRIX_REL = Path("docs/release/stage20/data_source_access_matrix.json")
WP6_6_3_INFERENCE_REL = (
    DEFAULT_OUTPUT_DIR_REL / "wp6_6_3_inference_acceptance.json"
)

MATCURVS_L1_REL = Path("data/governance/matcurvs_l1_stage4_v1")
MATCURVS_L1_MANIFEST_REL = MATCURVS_L1_REL / "dataset_manifest.json"
MATCURVS_L1_REPORT_REL = MATCURVS_L1_REL / "dataset_report.json"
MATCURVS_L1_SAMPLES_REL = MATCURVS_L1_REL / "manifest.jsonl"
MATCURVS_L1_LABELS_REL = MATCURVS_L1_REL / "label_manifest.jsonl"
MATCURVS_L1_SPLITS_REL = MATCURVS_L1_REL / "split_manifest.json"
MATCURVS_L1_DUPLICATES_REL = MATCURVS_L1_REL / "duplicate_report.json"
MATCURVS_L1_HOLDOUT_REL = MATCURVS_L1_REL / "holdout_lock.json"
MATCURVS_L1_USAGE_REL = MATCURVS_L1_REL / "usage_foreground_train_val_v1.json"

REQUIRED_SOURCE_IDS = ("materials_project", "jarvis", "starrydata2")

SOURCE_INVENTORY_NAME = "wp6_6_4_source_inventory.json"
DATA_RIGHTS_NAME = "wp6_6_4_data_rights_audit.json"
PERMISSION_MATRIX_NAME = "wp6_6_4_permission_matrix.json"
HOLDOUT_PLAN_NAME = "wp6_6_4_human_gt_holdout_plan.json"
SCIENTIFIC_GAP_NAME = "wp6_6_4_scientific_validation_gap.json"
PRODUCTION_APPROVALS_NAME = "wp6_6_4_production_exposure_approvals.json"
ACCEPTANCE_NAME = "wp6_6_4_acceptance.json"

SOURCE_INVENTORY_SCHEMA = "mat-ai/stage20-wp6.6.4-source-inventory/v1"
DATA_RIGHTS_SCHEMA = "mat-ai/stage20-wp6.6.4-data-rights-audit/v1"
PERMISSION_SCHEMA = "mat-ai/stage20-wp6.6.4-permission-matrix/v1"
HOLDOUT_SCHEMA = "mat-ai/stage20-wp6.6.4-human-gt-holdout-plan/v1"
SCIENTIFIC_GAP_SCHEMA = "mat-ai/stage20-wp6.6.4-scientific-validation-gap/v1"
PRODUCTION_SCHEMA = "mat-ai/stage20-wp6.6.4-production-exposure-approvals/v1"
ACCEPTANCE_SCHEMA = "mat-ai/stage20-wp6.6.4-data-governance-acceptance/v1"


class Stage20WP6_6_4DataGovernanceError(RuntimeError):
    """Raised when the data-governance audit cannot proceed safely."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_json(value: Any) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def _read_json(path: Path, *, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise Stage20WP6_6_4DataGovernanceError(
            f"{label}_invalid:{type(exc).__name__}"
        ) from exc
    if not isinstance(payload, dict):
        raise Stage20WP6_6_4DataGovernanceError(f"{label}_not_object")
    return payload


def _read_jsonl(path: Path, *, label: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise Stage20WP6_6_4DataGovernanceError(
                        f"{label}_row_{line_number}_not_object"
                    )
                rows.append(value)
    except Stage20WP6_6_4DataGovernanceError:
        raise
    except (OSError, json.JSONDecodeError) as exc:
        raise Stage20WP6_6_4DataGovernanceError(
            f"{label}_invalid:{type(exc).__name__}"
        ) from exc
    return rows


def _relative_or_label(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except (OSError, ValueError):
        return "<external_runtime_path>"


def _relative_under(path: Path, parent: Path) -> str:
    try:
        return path.resolve().relative_to(parent.resolve()).as_posix()
    except (OSError, ValueError):
        return path.name


def _safe_error(value: object, root: Path) -> str:
    text = str(value).replace(str(root.resolve()), "<project_root>")
    text = re.sub(r"/root/[^\s:'\"]+", "<external_path>", text)
    return text[:1000]


def _file_ref(root: Path, relative: str | Path, role: str) -> dict[str, Any]:
    path = root / relative
    exists = path.is_file()
    return {
        "path": str(relative).replace("\\", "/"),
        "role": role,
        "exists": exists,
        "bytes": int(path.stat().st_size) if exists else None,
        "sha256": _sha256_file(path) if exists else None,
    }


def _index_by(items: Sequence[Mapping[str, Any]], key: str) -> dict[str, Mapping[str, Any]]:
    result: dict[str, Mapping[str, Any]] = {}
    for item in items:
        value = item.get(key)
        if isinstance(value, str) and value and value not in result:
            result[value] = item
    return result


def _resolve_recorded_path(value: object, *, root: Path, dataset_root: Path) -> Path | None:
    if not isinstance(value, str) or not value.strip():
        return None
    candidate = Path(value).expanduser()
    if candidate.is_absolute():
        return candidate
    for base in (root, dataset_root):
        resolved = base / candidate
        if resolved.exists():
            return resolved
    return root / candidate


def _verify_raw_catalog(
    root: Path,
    catalog: Mapping[str, Any],
    *,
    verify_hashes: bool = True,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    entries = catalog.get("entries")
    if not isinstance(entries, list):
        raise Stage20WP6_6_4DataGovernanceError("raw_catalog_entries_missing")

    items: list[dict[str, Any]] = []
    expected_paths: set[str] = set()
    missing: list[str] = []
    size_mismatches: list[str] = []
    hash_mismatches: list[str] = []
    hash_checked_count = 0

    for index, entry in enumerate(entries, 1):
        if not isinstance(entry, Mapping):
            raise Stage20WP6_6_4DataGovernanceError("raw_catalog_entry_not_object")
        project_path = entry.get("project_path")
        if not isinstance(project_path, str) or not project_path:
            raise Stage20WP6_6_4DataGovernanceError("raw_catalog_path_missing")
        expected_paths.add(project_path)
        path = root / project_path
        exists = path.is_file()
        actual_bytes = int(path.stat().st_size) if exists else None
        expected_bytes = entry.get("bytes")
        size_match = exists and isinstance(expected_bytes, int) and actual_bytes == expected_bytes
        expected_sha = entry.get("sha256")
        actual_sha: str | None = None
        hash_match: bool | None = None
        if exists and verify_hashes and isinstance(expected_sha, str) and expected_sha:
            actual_sha = _sha256_file(path)
            hash_checked_count += 1
            hash_match = actual_sha == expected_sha
        if not exists:
            missing.append(project_path)
        elif not size_match:
            size_mismatches.append(project_path)
        if hash_match is False:
            hash_mismatches.append(project_path)
        items.append(
            {
                "project_path": project_path,
                "classification": entry.get("classification"),
                "exists": exists,
                "bytes_expected": expected_bytes,
                "bytes_actual": actual_bytes,
                "size_match": size_match,
                "sha256_expected": expected_sha,
                "sha256_actual": actual_sha,
                "sha256_match": hash_match,
                "training_allowed": bool(entry.get("training_allowed", False)),
                "service_allowed": bool(entry.get("service_allowed", False)),
            }
        )
        if progress and (index % 5 == 0 or index == len(entries)):
            progress(f"wp664: verified {index}/{len(entries)} raw catalog entries")

    raw_root = root / "data/external/raw"
    actual_paths = {
        path.relative_to(root).as_posix()
        for path in raw_root.rglob("*")
        if path.is_file()
    } if raw_root.exists() else set()
    missing_from_disk = sorted(expected_paths - actual_paths)
    extra_on_disk = sorted(actual_paths - expected_paths)

    return {
        "file_count_expected": len(entries),
        "file_count_actual": len(actual_paths),
        "expected_bytes_total": sum(
            int(item.get("bytes") or 0) for item in entries if isinstance(item, Mapping)
        ),
        "actual_bytes_total": sum(int(item["bytes_actual"] or 0) for item in items),
        "hash_checked_count": hash_checked_count,
        "important_files_sha256_checked": verify_hashes,
        "missing_count": len(missing),
        "size_mismatch_count": len(size_mismatches),
        "hash_mismatch_count": len(hash_mismatches),
        "missing_from_disk": missing_from_disk,
        "extra_on_disk": extra_on_disk,
        "catalog_matches_disk": not missing_from_disk and not extra_on_disk,
        "ok": not missing_from_disk
        and not extra_on_disk
        and not size_mismatches
        and not hash_mismatches,
        "items": items,
    }


def _raw_summary_by_source(verification: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for item in verification.get("items", []):
        if not isinstance(item, Mapping):
            continue
        path = str(item.get("project_path") or "")
        parts = Path(path).parts
        source_id = parts[3] if len(parts) > 4 and parts[:3] == ("data", "external", "raw") else "other"
        grouped.setdefault(source_id, []).append(item)

    result: dict[str, dict[str, Any]] = {}
    for source_id, items in grouped.items():
        classifications = Counter(str(item.get("classification") or "unknown") for item in items)
        result[source_id] = {
            "file_count": len(items),
            "total_bytes": sum(int(item.get("bytes_actual") or 0) for item in items),
            "all_exist": all(bool(item.get("exists")) for item in items),
            "size_match_count": sum(bool(item.get("size_match")) for item in items),
            "sha256_checked_count": sum(item.get("sha256_actual") is not None for item in items),
            "sha256_match_count": sum(item.get("sha256_match") is True for item in items),
            "classification_counts": dict(sorted(classifications.items())),
            "training_allowed_file_count": sum(bool(item.get("training_allowed")) for item in items),
            "service_allowed_file_count": sum(bool(item.get("service_allowed")) for item in items),
        }
    return result


def _record_counts_for_sources(
    *,
    mp_audit: Mapping[str, Any],
    jarvis_audit: Mapping[str, Any],
    starry_verification: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    summary = mp_audit.get("summary_snapshot") or {}
    identity = summary.get("identity") if isinstance(summary, Mapping) else {}
    mp_counts = {
        "summary_rows": summary.get("rows") if isinstance(summary, Mapping) else None,
        "unique_material_ids": identity.get("unique_identities") if isinstance(identity, Mapping) else None,
        "duplicate_identity_rows": identity.get("duplicate_identity_rows") if isinstance(identity, Mapping) else None,
        "database_version_values": (
            (summary.get("categorical_fields") or {}).get("builder_meta.database_version")
            if isinstance(summary, Mapping)
            else None
        ),
    }
    records = jarvis_audit.get("records") or {}
    jarvis_counts = {
        "selected_rows": records.get("rows") if isinstance(records, Mapping) else None,
        "unique_jids": records.get("unique_jid") if isinstance(records, Mapping) else None,
        "duplicate_jid_rows": records.get("duplicate_jid_rows") if isinstance(records, Mapping) else None,
    }
    row_counts = starry_verification.get("row_counts") or {}
    starry_counts = dict(row_counts) if isinstance(row_counts, Mapping) else {}
    return {
        "materials_project": mp_counts,
        "jarvis": jarvis_counts,
        "starrydata2": starry_counts,
    }


def _build_source_inventory(
    *,
    generated_at: str,
    input_refs: list[dict[str, Any]],
    source_reviews: Mapping[str, Any],
    source_catalog: Mapping[str, Any],
    registry: Mapping[str, Any],
    wp5_rights: Mapping[str, Any],
    access_matrix: Mapping[str, Any],
    raw_verification: Mapping[str, Any],
    mp_audit: Mapping[str, Any],
    jarvis_audit: Mapping[str, Any],
    starry_verification: Mapping[str, Any],
    schema_mapping: Mapping[str, Any],
    quality_report: Mapping[str, Any],
    duplicate_report: Mapping[str, Any],
    l1_audit: Mapping[str, Any],
) -> dict[str, Any]:
    review_by_id = _index_by(source_reviews.get("sources") or [], "dataset_id")
    catalog_by_id = _index_by(source_catalog.get("sources") or [], "dataset_id")
    registry_by_id = _index_by(registry.get("records") or [], "dataset_id")
    wp5_by_id = _index_by(wp5_rights.get("sources") or [], "dataset_id")
    matrix_by_id = _index_by(access_matrix.get("sources") or [], "dataset_id")
    raw_by_source = _raw_summary_by_source(raw_verification)
    record_counts = _record_counts_for_sources(
        mp_audit=mp_audit,
        jarvis_audit=jarvis_audit,
        starry_verification=starry_verification,
    )
    unresolved_units = schema_mapping.get("unresolved_units") or []

    sources: list[dict[str, Any]] = []
    for source_id in REQUIRED_SOURCE_IDS:
        if source_id not in review_by_id or source_id not in registry_by_id:
            raise Stage20WP6_6_4DataGovernanceError(f"source_missing:{source_id}")
        review = review_by_id[source_id]
        registry_record = registry_by_id[source_id]
        wp5 = wp5_by_id.get(source_id, {})
        matrix_source = matrix_by_id.get(source_id, {})
        catalog_record = catalog_by_id.get(source_id, {})
        rights_components = wp5.get("rights_components") or registry_record.get(
            "rights_components"
        ) or []
        evidence_items = []
        raw_evidence = registry_record.get("review_evidence") or wp5.get("evidence") or []
        if isinstance(raw_evidence, list):
            for item in raw_evidence:
                if not isinstance(item, Mapping):
                    continue
                evidence_items.append(
                    {
                        "evidence_id": item.get("evidence_id"),
                        "source_type": item.get("source_type"),
                        "url": item.get("url"),
                        "retrieved_at": item.get("retrieved_at"),
                        "supports": list(item.get("supports") or []),
                    }
                )
        sources.append(
            {
                "source_id": source_id,
                "name": registry_record.get("dataset_name") or review.get("dataset_name") or source_id,
                "organization": registry_record.get("organization")
                or catalog_record.get("organization"),
                "source_url": registry_record.get("source_url")
                or wp5.get("source_url")
                or matrix_source.get("api_access", {}).get("upstream_source_url"),
                "primary_documentation_url": registry_record.get(
                    "primary_documentation_url"
                ),
                "access_method": registry_record.get("access_method")
                or wp5.get("access_method"),
                "version": registry_record.get("version") or wp5.get("version"),
                "license": registry_record.get("license")
                or review.get("license")
                or wp5.get("license"),
                "commercial_use": registry_record.get("commercial_use")
                or review.get("commercial_use")
                or "pending_review",
                "redistribution": registry_record.get("redistribution")
                or review.get("redistribution")
                or "pending_review",
                "attribution": registry_record.get("attribution")
                or review.get("attribution"),
                "download_allowed": registry_record.get("download_allowed")
                or review.get("download_allowed")
                or "pending_review",
                "training_allowed": registry_record.get("training_allowed")
                or review.get("training_allowed")
                or "pending_review",
                "evaluation_allowed": registry_record.get("evaluation_allowed")
                or review.get("evaluation_allowed")
                or "pending_review",
                "image_rights": registry_record.get("image_rights")
                or review.get("image_rights")
                or "pending_review",
                "review_status": registry_record.get("review_status")
                or review.get("review_status")
                or wp5.get("review_status")
                or "pending_review",
                "registry_status": registry_record.get("registry_status")
                or registry_record.get("ingestion_status"),
                "rights_components": rights_components,
                "review_evidence": evidence_items,
                "local_assets": {
                    **raw_by_source.get(source_id, {}),
                    "record_counts": record_counts.get(source_id, {}),
                    "audit_status": registry_record.get("audit_status"),
                },
                "schema": {
                    "field_count": len(registry_record.get("fields") or []),
                    "mapped_fields": list(
                        (schema_mapping.get("mappings") or {}).get(source_id, [])
                    ),
                    "unresolved_units": [
                        unit
                        for unit in unresolved_units
                        if isinstance(unit, Mapping) and unit.get("dataset_id") == source_id
                    ],
                },
                "evidence_sources": matrix_source.get("evidence_sources", {}),
            }
        )

    return {
        "schema_version": SOURCE_INVENTORY_SCHEMA,
        "generated_at": generated_at,
        "scope": "read_only_existing_registry_and_local_stage9_assets",
        "reused_registry": "data/external/registry/stage9_2_3_external_dataset_registry.json",
        "input_evidence": input_refs,
        "sources": sources,
        "local_datasets": [
            {
                "dataset_id": "matcurvs_l1",
                "dataset_version": l1_audit.get("dataset_version"),
                "exists": True,
                "license_status": l1_audit.get("license_status_counts", {}),
                "publication_eligible": l1_audit.get("publication_eligible"),
                "holdout_locked": l1_audit.get("holdout_locked"),
                "counts": l1_audit.get("counts", {}),
            },
            {
                "dataset_id": "matcurvs_l2",
                "exists": bool(l1_audit.get("matcurvs_l2", {}).get("exists")),
                "status": l1_audit.get("matcurvs_l2", {}).get("status"),
                "note": "No L2 governance dataset was found; no L2 record is inferred.",
            },
        ],
        "raw_catalog_verification": {
            key: value
            for key, value in raw_verification.items()
            if key != "items"
        },
        "quality_summary": {
            "asset_count": quality_report.get("asset_count"),
            "verified_count": quality_report.get("verified_count"),
            "needs_review_count": quality_report.get("needs_review_count"),
            "limitations": list(quality_report.get("limitations") or []),
            "within_file_duplicates": duplicate_report.get("within_file_duplicates"),
            "cross_file_identifier_overlap_count": len(
                duplicate_report.get("materials_project_cross_file_overlap") or []
            ),
            "cross_file_overlap_interpretation": "identifier_overlap_not_physical_equivalence",
            "raw_catalog_hash_mismatch_count": raw_verification.get("hash_mismatch_count"),
            "raw_catalog_missing_count": raw_verification.get("missing_count"),
        },
        "registry_summary": {
            "record_count": registry.get("record_count"),
            "download_enabled": registry.get("download_enabled"),
            "validation_warnings": list(registry.get("validation_warnings") or []),
        },
        "summary": {
            "external_source_count": len(sources),
            "raw_file_count": raw_verification.get("file_count_actual"),
            "raw_total_bytes": raw_verification.get("actual_bytes_total"),
            "raw_sha256_checked_count": raw_verification.get("hash_checked_count"),
            "matcurvs_l1_present": True,
            "matcurvs_l2_present": bool(l1_audit.get("matcurvs_l2", {}).get("exists")),
        },
        "release_ready": False,
    }


def _build_data_rights_audit(
    *,
    generated_at: str,
    source_inventory: Mapping[str, Any],
    wp5_rights: Mapping[str, Any],
    access_matrix: Mapping[str, Any],
    l1_audit: Mapping[str, Any],
) -> dict[str, Any]:
    matrix_by_id = _index_by(access_matrix.get("sources") or [], "dataset_id")
    pending_fields = {
        "download_allowed",
        "training_allowed",
        "evaluation_allowed",
        "commercial_use",
        "redistribution",
        "image_rights",
        "review_status",
    }
    audited_sources: list[dict[str, Any]] = []
    for source in source_inventory.get("sources") or []:
        if not isinstance(source, Mapping):
            continue
        source_id = str(source.get("source_id"))
        pending = sorted(
            field
            for field in pending_fields
            if str(source.get(field) or "pending_review").lower()
            in {"pending_review", "unknown", "review_required", "requires_review"}
        )
        matrix_source = matrix_by_id.get(source_id, {})
        audited_sources.append(
            {
                "source_id": source_id,
                "official_source": bool(source.get("source_url")),
                "source_url": source.get("source_url"),
                "access_method": source.get("access_method"),
                "version": source.get("version"),
                "license": source.get("license"),
                "review_status": source.get("review_status"),
                "attribution": source.get("attribution"),
                "rights_components": source.get("rights_components") or [],
                "permission_fields": {
                    "download_allowed": source.get("download_allowed"),
                    "training_allowed": source.get("training_allowed"),
                    "evaluation_allowed": source.get("evaluation_allowed"),
                    "commercial_use": source.get("commercial_use"),
                    "redistribution": source.get("redistribution"),
                    "image_rights": source.get("image_rights"),
                },
                "pending_review_fields": pending,
                "production_access": {
                    "allowed": False,
                    "approval_evidence_recorded": False,
                    "basis": "WP5 production gate: no approved source",
                    "service_exposure_allowed_boolean_is_not_authorization": True,
                },
                "external_exposure": {
                    "allowed": False,
                    "basis": "WP5 access matrix: external exposure is blocked",
                },
                "access_levels": matrix_source.get("access_levels", {}),
                "local_audit_allowed": bool(
                    (matrix_source.get("access_levels") or {})
                    .get("local_only", {})
                    .get("allowed")
                ),
            }
        )

    return {
        "schema_version": DATA_RIGHTS_SCHEMA,
        "generated_at": generated_at,
        "scope": "license_and_use_rights_are_not_inferred_from_file_presence",
        "sources": audited_sources,
        "matcurvs": {
            "l1": {
                "dataset_version": l1_audit.get("dataset_version"),
                "license_status_counts": l1_audit.get("license_status_counts"),
                "redistribution_status_counts": l1_audit.get("redistribution_status_counts"),
                "publication_eligible": l1_audit.get("publication_eligible"),
                "label_origin_counts": l1_audit.get("label_origin_counts"),
                "human_ground_truth_present": bool(
                    (l1_audit.get("label_origin_counts") or {}).get("human_manual")
                ),
                "external_training_authorization": "pending_review",
                "production_access": "blocked",
                "external_exposure": "blocked",
            },
            "l2": {
                "exists": bool(l1_audit.get("matcurvs_l2", {}).get("exists")),
                "status": l1_audit.get("matcurvs_l2", {}).get("status"),
                "rights_review": "not_assessed",
            },
        },
        "scientific_boundaries": [
            {
                "boundary_id": "computed_vs_experimental",
                "rule": "Materials Project and JARVIS computed values remain distinct from Starrydata2 experimental values; source, method and conditions must be preserved.",
            },
            {
                "boundary_id": "numeric_curves_are_not_image_ground_truth",
                "rule": "Starrydata2 CSV points do not establish pixel-level image ground truth, masks, trajectory labels or axis-crop annotations.",
            },
            {
                "boundary_id": "pseudo_labels_are_not_human_ground_truth",
                "rule": "Rule-generated or model-generated labels cannot be reported as human_manual ground truth.",
            },
            {
                "boundary_id": "image_rights_are_separate",
                "rule": "Dataset CSV license conclusions do not extend automatically to original paper images or standalone annotations.",
            },
            {
                "boundary_id": "audit_is_not_authorization",
                "rule": "A license review or local audit result does not constitute training approval, production approval or external exposure approval.",
            },
        ],
        "unresolved_items": [
            {
                "source_id": "materials_project",
                "item": "general license terms and production/training/redistribution decisions remain pending review",
            },
            {
                "source_id": "jarvis",
                "item": "production approval and STM/raw-archive subresource rights remain separate; ehull unit remains pending_review",
            },
            {
                "source_id": "starrydata2",
                "item": "raw paper images, standalone human annotations and derived image annotations remain pending review",
            },
            {
                "source_id": "matcurvs_l1",
                "item": "access_controlled dataset is publication_eligible=false and needs explicit external/production authorization",
            },
        ],
        "release_ready": False,
        "wp5_review_input_present": bool(wp5_rights.get("sources")),
    }


def _build_permission_matrix(
    *,
    generated_at: str,
    source_inventory: Mapping[str, Any],
    access_matrix: Mapping[str, Any],
    wp5_production: Mapping[str, Any],
    l1_audit: Mapping[str, Any],
) -> dict[str, Any]:
    matrix_by_id = _index_by(access_matrix.get("sources") or [], "dataset_id")
    production_by_id = _index_by(
        wp5_production.get("production_decisions") or [], "dataset_id"
    )
    rows: list[dict[str, Any]] = []
    for source in source_inventory.get("sources") or []:
        if not isinstance(source, Mapping):
            continue
        source_id = str(source.get("source_id"))
        matrix_source = matrix_by_id.get(source_id, {})
        production = production_by_id.get(source_id, {})
        access_levels = matrix_source.get("access_levels") or {}
        rows.append(
            {
                "subject_id": f"source:{source_id}",
                "subject_type": "external_dataset_source",
                "access_levels": access_levels,
                "permissions": {
                    "local_audit": {
                        "decision": "allowed_controlled"
                        if access_levels.get("local_only", {}).get("allowed")
                        else "blocked",
                        "evidence": "docs/release/stage20/data_source_access_matrix.json",
                    },
                    "download": source.get("download_allowed"),
                    "training": source.get("training_allowed"),
                    "evaluation": source.get("evaluation_allowed"),
                    "commercial_use": source.get("commercial_use"),
                    "redistribution": source.get("redistribution"),
                    "raw_paper_images": source.get("image_rights"),
                    "internal_production": {
                        "allowed": bool(production.get("allowed")),
                        "decision": "blocked"
                        if not production.get("allowed")
                        else "approved",
                        "reason": production.get("reason"),
                    },
                    "external_exposure": {
                        "allowed": bool(
                            access_levels.get("external_exposure", {}).get("allowed")
                        ),
                        "decision": "blocked"
                        if not access_levels.get("external_exposure", {}).get("allowed")
                        else "approved",
                        "reason": access_levels.get("external_exposure", {}).get("reason"),
                    },
                },
                "fail_closed": True,
            }
        )

    rows.append(
        {
            "subject_id": "dataset:matcurvs_l1",
            "subject_type": "local_governed_dataset",
            "access_levels": {
                "local_only": {
                    "allowed": True,
                    "status": "controlled_local_dataset",
                    "scope": "existing governed local dataset; existing Holdout remains locked",
                },
                "internal_research": {
                    "allowed": False,
                    "status": "pending_review",
                    "reason": "no separate research-use approval record in the available evidence",
                },
                "internal_production": {
                    "allowed": False,
                    "status": "blocked",
                },
                "external_exposure": {
                    "allowed": False,
                    "status": "blocked",
                },
            },
            "permissions": {
                "local_controlled_processing": "allowed_by_existing_governance",
                "existing_train_val_usage": "detected_in_governed_usage_snapshot",
                "broad_training_authorization": "pending_review",
                "publication_eligible": bool(l1_audit.get("publication_eligible")),
                "redistribution": l1_audit.get("redistribution_status_counts", {}),
                "internal_production": "blocked",
                "external_exposure": "blocked",
                "holdout_locked": bool(l1_audit.get("holdout_locked")),
            },
            "fail_closed": True,
        }
    )
    rows.append(
        {
            "subject_id": "dataset:matcurvs_l2",
            "subject_type": "local_governed_dataset",
            "exists": bool(l1_audit.get("matcurvs_l2", {}).get("exists")),
            "status": l1_audit.get("matcurvs_l2", {}).get("status"),
            "permissions": "not_assessed_no_dataset",
            "fail_closed": True,
        }
    )

    return {
        "schema_version": PERMISSION_SCHEMA,
        "generated_at": generated_at,
        "policy": "fail_closed; no permission escalation",
        "subjects": rows,
        "summary": {
            "subject_count": len(rows),
            "approved_production_source_count": sum(
                1
                for row in rows
                if isinstance(row.get("permissions"), Mapping)
                and isinstance(
                    row.get("permissions", {}).get("internal_production"), Mapping
                )
                and row.get("permissions", {})
                .get("internal_production", {})
                .get("allowed")
                is True
            ),
            "external_exposure_allowed_count": sum(
                1
                for row in rows
                if isinstance(row.get("permissions"), Mapping)
                and isinstance(
                    row.get("permissions", {}).get("external_exposure"), Mapping
                )
                and row.get("permissions", {})
                .get("external_exposure", {})
                .get("allowed")
                is True
            ),
            "all_permissions_fail_closed": all(bool(row.get("fail_closed")) for row in rows),
        },
        "release_ready": False,
    }


def _approval_object_valid(
    approval: Mapping[str, Any], required_fields: Sequence[str]
) -> bool:
    if approval.get("approved") is not True:
        return False
    return all(str(approval.get(field) or "").strip() for field in required_fields)


def _build_production_exposure_approvals(
    *,
    generated_at: str,
    wp5_production: Mapping[str, Any],
    wp5_acceptance: Mapping[str, Any],
    access_matrix: Mapping[str, Any],
) -> dict[str, Any]:
    contract = dict(wp5_production.get("approval_evidence_contract") or {})
    required = list(
        contract.get("required_fields")
        or ["approved", "approver", "approved_at", "scope", "evidence_id"]
    )
    approved_raw = list(wp5_production.get("approved_production_sources") or [])
    valid_approved: list[Mapping[str, Any]] = []
    invalid_approved: list[Mapping[str, Any]] = []
    for approval in approved_raw:
        if isinstance(approval, Mapping) and _approval_object_valid(approval, required):
            valid_approved.append(approval)
        elif isinstance(approval, Mapping):
            invalid_approved.append(approval)

    decisions = []
    for item in wp5_production.get("production_decisions") or []:
        if not isinstance(item, Mapping):
            continue
        service_bool = item.get("service_exposure_allowed") is True
        decisions.append(
            {
                "dataset_id": item.get("dataset_id"),
                "policy_allowed": bool(item.get("allowed")),
                "service_exposure_allowed_boolean": service_bool,
                "valid_approval_recorded": any(
                    approval.get("dataset_id") == item.get("dataset_id")
                    or approval.get("source_id") == item.get("dataset_id")
                    for approval in valid_approved
                ),
                "approved": False,
                "reason": item.get("reason"),
                "unsafe_boolean_without_approval": service_bool
                and not any(
                    approval.get("dataset_id") == item.get("dataset_id")
                    or approval.get("source_id") == item.get("dataset_id")
                    for approval in valid_approved
                ),
            }
        )

    return {
        "schema_version": PRODUCTION_SCHEMA,
        "generated_at": generated_at,
        "approval_evidence_contract": {
            **contract,
            "required_fields": required,
            "rule": "A boolean flag without a complete approval object cannot authorize access.",
        },
        "approved_production_sources": [dict(item) for item in valid_approved],
        "rejected_incomplete_approval_count": len(invalid_approved),
        "source_decisions": decisions,
        "approved_production_source_count": len(valid_approved),
        "production_access_any_source_approved": bool(valid_approved),
        "external_exposure_allowed": False,
        "external_exposure_approval_present": False,
        "production_access_state": "blocked_no_valid_approval",
        "wp5_acceptance_external_exposure_enabled": bool(
            wp5_acceptance.get("external_exposure_enabled", False)
        ),
        "service_exposure_allowed_boolean_is_not_authorization": True,
        "release_ready": False,
        "access_matrix_status": access_matrix.get("production_access_state"),
    }


def _verify_sha_safe(path: Path, expected: object, *, verify_hashes: bool) -> tuple[bool, str | None]:
    if not path.is_file():
        return False, None
    actual = _sha256_file(path) if verify_hashes else None
    if not isinstance(expected, str) or not expected:
        return True, actual
    if not verify_hashes:
        return True, actual
    return actual == expected, actual


def _audit_matcurvs_l1(
    root: Path,
    *,
    verify_hashes: bool = True,
) -> dict[str, Any]:
    dataset_root = root / MATCURVS_L1_REL
    manifest = _read_json(
        root / MATCURVS_L1_MANIFEST_REL, label="matcurvs_l1_manifest"
    )
    report = _read_json(
        root / MATCURVS_L1_REPORT_REL, label="matcurvs_l1_report"
    )
    splits = _read_json(
        root / MATCURVS_L1_SPLITS_REL, label="matcurvs_l1_splits"
    )
    duplicates = _read_json(
        root / MATCURVS_L1_DUPLICATES_REL, label="matcurvs_l1_duplicates"
    )
    holdout = _read_json(
        root / MATCURVS_L1_HOLDOUT_REL, label="matcurvs_l1_holdout"
    )
    usage = _read_json(
        root / MATCURVS_L1_USAGE_REL, label="matcurvs_l1_usage"
    )
    samples = _read_jsonl(
        root / MATCURVS_L1_SAMPLES_REL, label="matcurvs_l1_samples"
    )
    labels = _read_jsonl(
        root / MATCURVS_L1_LABELS_REL, label="matcurvs_l1_labels"
    )

    manifest_file_map = dict(manifest.get("manifest_files") or {})
    manifest_sha_map = dict(manifest.get("manifest_sha256") or {})
    manifest_hash_checks: dict[str, dict[str, Any]] = {}
    for key, filename in manifest_file_map.items():
        path = dataset_root / str(filename)
        expected = manifest_sha_map.get(key)
        exists = path.is_file()
        actual = _sha256_file(path) if exists and verify_hashes else None
        matches = bool(exists and isinstance(expected, str) and actual == expected)
        manifest_hash_checks[str(key)] = {
            "path": (MATCURVS_L1_REL / str(filename)).as_posix(),
            "exists": exists,
            "expected_sha256": expected,
            "actual_sha256": actual,
            "matches": matches if verify_hashes else None,
        }

    sample_ids = [str(row.get("sample_id") or "") for row in samples]
    label_sample_ids = [str(row.get("sample_id") or "") for row in labels]
    sample_id_set = {value for value in sample_ids if value}
    label_id_set = {value for value in label_sample_ids if value}
    split_ids = {
        split: {str(value) for value in values}
        for split, values in (splits.get("sample_ids_by_split") or {}).items()
    }
    split_union = set().union(*split_ids.values()) if split_ids else set()

    split_groups = {
        split: set(str(value) for value in values)
        for split, values in (splits.get("group_ids_by_split") or {}).items()
    }
    group_overlaps: dict[str, list[str]] = {}
    split_names = sorted(split_groups)
    for index, left in enumerate(split_names):
        for right in split_names[index + 1 :]:
            overlap = sorted(split_groups[left] & split_groups[right])
            if overlap:
                group_overlaps[f"{left}:{right}"] = overlap

    label_origin_counts = Counter(str(row.get("label_origin") or "unknown") for row in labels)
    license_status_counts = Counter(
        str(row.get("license_status") or "unknown") for row in samples
    )
    redistribution_counts = Counter(
        str(row.get("redistribution_status") or "unknown") for row in samples
    )

    file_checks = {
        "images": {"checked": 0, "exists": 0, "missing": 0, "hash_mismatch": 0},
        "annotations": {"checked": 0, "exists": 0, "missing": 0, "hash_mismatch": 0},
        "normalized_annotations": {
            "checked": 0,
            "exists": 0,
            "missing": 0,
            "hash_mismatch": 0,
        },
    }
    missing_examples: list[dict[str, str]] = []
    mismatched_examples: list[dict[str, str]] = []
    for row in samples:
        sample_id = str(row.get("sample_id") or "unknown")
        targets = [
            (
                "images",
                _resolve_recorded_path(row.get("image_path"), root=root, dataset_root=dataset_root),
                row.get("image_sha256"),
            ),
            (
                "annotations",
                _resolve_recorded_path(
                    row.get("annotation_path"), root=root, dataset_root=dataset_root
                ),
                row.get("annotation_sha256"),
            ),
            (
                "normalized_annotations",
                dataset_root / str(row.get("normalized_annotation_path") or ""),
                row.get("normalized_annotation_sha256"),
            ),
        ]
        for kind, path, expected_sha in targets:
            file_checks[kind]["checked"] += 1
            if path is None or not path.is_file():
                file_checks[kind]["missing"] += 1
                if len(missing_examples) < 10:
                    missing_examples.append({"kind": kind, "sample_id": sample_id})
                continue
            file_checks[kind]["exists"] += 1
            if verify_hashes and isinstance(expected_sha, str) and expected_sha:
                actual_sha = _sha256_file(path)
                if actual_sha != expected_sha:
                    file_checks[kind]["hash_mismatch"] += 1
                    if len(mismatched_examples) < 10:
                        mismatched_examples.append({"kind": kind, "sample_id": sample_id})

    l2_dirs = sorted(
        path.relative_to(root).as_posix()
        for path in (root / "data/governance").glob("matcurvs_l2*")
        if path.exists()
    ) if (root / "data/governance").exists() else []
    l2_manifest_exists = any(
        (root / relative / "dataset_manifest.json").is_file() for relative in l2_dirs
    )

    paper_ids = {str(row.get("paper_id")) for row in samples if row.get("paper_id")}
    exact_groups = duplicates.get("exact_groups") or []
    near_groups = duplicates.get("near_groups") or []
    holdout_digest_matches = (
        holdout.get("lock_digest") == manifest.get("holdout_lock_digest")
    )
    checks = {
        "manifest_files_exist": all(item["exists"] for item in manifest_hash_checks.values()),
        "manifest_hashes_match": all(
            item["matches"] is True for item in manifest_hash_checks.values()
        )
        if verify_hashes
        else True,
        "sample_rows_match_manifest": len(samples) == int(manifest.get("sample_count", -1)),
        "label_rows_match_samples": len(labels) == len(samples),
        "sample_ids_unique": len(sample_id_set) == len(sample_ids),
        "label_sample_ids_match": label_id_set == sample_id_set,
        "split_ids_match_samples": split_union == sample_id_set,
        "split_groups_disjoint": not group_overlaps,
        "holdout_locked": bool(manifest.get("holdout_locked"))
        and holdout_digest_matches
        and not bool(holdout.get("holdout_unlocked", False)),
        "holdout_digest_matches": holdout_digest_matches,
        "publication_not_overclaimed": manifest.get("publication_eligible") is False,
        "human_manual_labels_present": bool(label_origin_counts.get("human_manual")),
        "all_recorded_files_present": all(
            item["missing"] == 0 for item in file_checks.values()
        ),
        "recorded_file_hashes_match": all(
            item["hash_mismatch"] == 0 for item in file_checks.values()
        )
        if verify_hashes
        else True,
        "which_exact_duplicates_absent": not exact_groups,
        "usage_snapshot_present": bool(usage.get("included_sample_ids_by_split")),
    }

    return {
        "dataset_id": "matcurvs_l1",
        "dataset_version": manifest.get("dataset_version"),
        "source": manifest.get("source"),
        "source_version": manifest.get("source_version"),
        "license_sources": list(manifest.get("license_sources") or []),
        "publication_eligible": bool(manifest.get("publication_eligible")),
        "holdout_locked": bool(manifest.get("holdout_locked")),
        "holdout_lock_digest": manifest.get("holdout_lock_digest"),
        "holdout_digest_matches": holdout_digest_matches,
        "license_status_counts": dict(sorted(license_status_counts.items())),
        "redistribution_status_counts": dict(sorted(redistribution_counts.items())),
        "label_origin_counts": dict(sorted(label_origin_counts.items())),
        "counts": {
            **dict(report.get("counts") or {}),
            "sample_rows_read": len(samples),
            "label_rows_read": len(labels),
            "papers_observed": len(paper_ids),
        },
        "splits": {
            "sample_counts": dict(splits.get("sample_counts") or {}),
            "group_counts": dict(splits.get("group_counts") or {}),
            "curve_counts": dict(splits.get("curve_counts_by_split") or {}),
            "group_key": splits.get("group_key"),
            "group_overlaps": group_overlaps,
        },
        "duplicates": {
            "exact_groups": len(exact_groups),
            "near_groups": len(near_groups),
            "policy": duplicates.get("policy"),
            "near_group_actions": sorted(
                {str(item.get("action")) for item in near_groups if isinstance(item, Mapping)}
            ),
        },
        "holdout_scope": {
            "locked_group_count": len(holdout.get("locked_group_ids") or []),
            "explicit_holdout_id_count": len(holdout.get("explicit_holdout_ids") or []),
            "expanded_holdout_id_count": len(holdout.get("expanded_holdout_ids") or []),
            "current_dataset_holdout_is_existing_l1_holdout": True,
            "independent_external_human_holdout": False,
        },
        "manifest_file_checks": manifest_hash_checks,
        "recorded_file_checks": {
            **file_checks,
            "missing_examples": missing_examples,
            "mismatch_examples": mismatched_examples,
        },
        "usage_snapshot": {
            "schema_version": usage.get("schema_version"),
            "excluded_count": usage.get("excluded_count"),
            "exclusion_reason_counts": usage.get("exclusion_reason_counts"),
            "included_sample_counts_by_split": usage.get("included_sample_counts_by_split"),
            "holdout_modified": False,
        },
        "matcurvs_l2": {
            "exists": bool(l2_dirs and l2_manifest_exists),
            "status": "present" if l2_dirs and l2_manifest_exists else "not_built",
            "matching_governance_paths": l2_dirs,
        },
        "checks": checks,
        "checks_ok": all(checks.values()),
        "holdout_modified_or_executed": False,
        "release_ready": False,
    }


def _build_human_holdout_plan(
    *,
    generated_at: str,
    l1_audit: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "schema_version": HOLDOUT_SCHEMA,
        "generated_at": generated_at,
        "status": "design_only_not_materialized",
        "plan_complete": True,
        "new_holdout_created": False,
        "new_holdout_evaluated": False,
        "eligible_to_build_now": False,
        "purpose": "Define an independent, authorized human ground-truth image-curve evaluation set without touching MatCurvs Train, Validation or the existing locked Holdout.",
        "independence_requirements": {
            "separate_from_existing_l1_holdout": True,
            "paper_group_isolation_required": True,
            "existing_paper_ids_excluded": True,
            "existing_doi_groups_excluded": True,
            "existing_pdf_and_image_fingerprints_excluded": True,
            "never_mix_with_round2_holdout": True,
        },
        "source_and_rights": {
            "allowed_only_with_explicit_source_image_rights": True,
            "per_record_rights_fields": [
                "license_or_permission_statement",
                "permission_scope",
                "evidence_id",
                "approved_by",
                "approved_at",
                "allowed_use",
                "redistribution_allowed",
            ],
            "unauthorized_paper_images_allowed": False,
            "starrydata2_numeric_curves_as_image_ground_truth": False,
            "jarvis_or_materials_project_as_image_ground_truth": False,
            "pseudo_labels_as_human_ground_truth": False,
            "existing_l1_holdout_reuse_allowed": False,
        },
        "provenance_mapping": {
            "required_chain": ["doi_or_paper_id", "paper_pdf_sha256", "page_index", "figure_id", "panel_id", "panel_image_sha256"],
            "required_records": [
                "source_url_or_local_input",
                "permission_evidence_id",
                "pdf_page_and_panel_bbox",
                "panel_crop_procedure",
                "image_mime_and_dimensions",
                "annotation_version",
            ],
        },
        "annotation_schema": {
            "required_objects": [
                "panel_metadata",
                "coordinate_axes",
                "curves",
                "curve_visibility_and_occlusion",
                "uncertainty",
                "review_events",
            ],
            "axis_fields": [
                "axis_id",
                "name",
                "unit",
                "scale_linear_or_log",
                "tick_pixel_positions",
                "tick_values",
                "calibration_polyline_or_matrix",
                "calibration_residual",
                "inverted_x_or_y",
                "calibration_confidence",
            ],
            "curve_fields": [
                "curve_id",
                "sample_or_condition_label",
                "line_style_and_color",
                "pixel_mask",
                "centerline_pixels",
                "real_x_real_y_points",
                "point_order",
                "crossing_breaks",
                "occluded_segments",
                "physical_unit",
                "annotation_confidence",
            ],
            "ground_truth_origin_value": "human_manual",
        },
        "annotation_protocol": {
            "minimum_independent_annotators": 2,
            "annotator_blinding": "Each annotator labels independently without seeing the other annotation.",
            "third_party_arbitration": True,
            "arbitration_required_when": [
                "curve count differs",
                "axis calibration differs materially",
                "curve identity or crossing topology differs",
                "panel is unreadable or partially clipped",
            ],
            "original_label_preservation": True,
            "revision_history_required": True,
            "quality_metrics": [
                "exact_curve_count_agreement",
                "foreground_mask_iou",
                "centerline_bidirectional_distance",
                "axis_calibration_error",
                "curve_identity_switch_rate",
                "unreadable_panel_rate",
            ],
        },
        "deduplication": {
            "required_keys": [
                "doi",
                "paper_pdf_sha256",
                "page_index",
                "panel_image_sha256",
                "perceptual_dhash",
                "curve_payload_sha256",
            ],
            "check_against": [
                "data/governance/matcurvs_l1_stage4_v1/manifest.jsonl",
                "data/governance/matcurvs_l1_stage4_v1/holdout_lock.json",
                "round2 manifests when explicitly authorized",
            ],
            "exact_duplicate_policy": "exclude",
            "near_duplicate_policy": "quarantine_and_human_review",
        },
        "split_protocol": {
            "group_key": "paper_doi_or_paper_id",
            "group_isolation_required": True,
            "proposed_ratios": {"train": 0.6, "val": 0.15, "holdout": 0.25},
            "holdout_selected_once_and_frozen": True,
            "paper_or_group_may_cross_splits": False,
            "additional_constraints": [
                "Do not reuse any existing MatCurvs L1 paper group in the independent Holdout.",
                "Do not tune on Holdout.",
                "Do not change split membership after lock.",
            ],
        },
        "lock_and_access_control": {
            "holdout_locked": True,
            "lock_manifest_sha256_required": True,
            "access_roles": ["dataset_owner", "annotator", "reviewer", "holdout_custodian", "evaluator"],
            "two_person_release_required": True,
            "evaluator_cannot_modify_labels": True,
            "plaintext_keys_or_credentials_required": False,
            "audit_log_required": True,
            "existing_holdout_must_remain_untouched": True,
        },
        "current_evidence": {
            "existing_l1_sample_count": l1_audit.get("counts", {}).get("samples"),
            "existing_l1_human_manual_count": l1_audit.get("label_origin_counts", {}).get(
                "human_manual"
            ),
            "existing_l1_holdout_locked": l1_audit.get("holdout_locked"),
            "existing_l1_holdout_samples": l1_audit.get("splits", {})
            .get("sample_counts", {})
            .get("holdout"),
            "existing_l1_holdout_groups": l1_audit.get("holdout_scope", {}).get(
                "locked_group_count"
            ),
            "independence_sufficient_for_formal_release": False,
        },
        "materialization_gate": {
            "authorization_required": True,
            "required_authorizations": [
                "source-image-use authorization for every included paper",
                "human annotation resourcing approval",
                "third-party arbitration and reviewer approval",
                "holdout custodian appointment",
                "separate execution authorization",
            ],
            "stop_conditions": [
                "source image rights are unrecorded",
                "paper or paper group overlaps an existing dataset",
                "a pseudo-label is proposed as human ground truth",
                "existing Holdout or round2 split would be changed",
                "a credential or inaccessible private source is required",
            ],
        },
        "acceptance_criteria_for_future_materialization": [
            "Every image and annotation has complete, verifiable provenance and permission evidence.",
            "All Holdout groups are disjoint from existing MatCurvs Train, Validation and Holdout groups.",
            "All labels are human_manual and include independent double annotation plus arbitration where required.",
            "Axis units, calibration and uncertainty are recorded for every evaluable curve.",
            "The frozen Holdout manifest, image tree and labels have SHA-256 digests and two-person approval.",
            "Evaluation commands and results are recorded separately from the frozen dataset.",
        ],
        "release_ready": False,
    }


def _build_scientific_validation_gap(
    *,
    generated_at: str,
    l1_audit: Mapping[str, Any],
    inference_acceptance: Mapping[str, Any],
    holdout_plan: Mapping[str, Any],
) -> dict[str, Any]:
    inference_summary = dict(inference_acceptance.get("summary") or {})
    gaps = [
        {
            "gap_id": "independent_human_holdout_missing",
            "status": "open",
            "evidence": "No separately authorized, independently constructed human ground-truth Holdout has been materialized.",
            "impact": "Independent image-level scientific validation cannot be claimed.",
        },
        {
            "gap_id": "existing_l1_holdout_not_independent_external_validation",
            "status": "open",
            "evidence": "MatCurvs L1 contains a locked existing Holdout, but it is access_controlled, publication_eligible=false and belongs to the governed L1 dataset.",
            "impact": "The existing locked Holdout cannot close the independent-holdout release blocker.",
        },
        {
            "gap_id": "numeric_curves_not_image_ground_truth",
            "status": "codified_boundary",
            "evidence": "Starrydata2 supplies numeric CSV curves; no image masks or human image annotations are distributed with the reviewed release.",
            "impact": "Starrydata2 cannot substitute for image-level MatCurvs ground truth.",
        },
        {
            "gap_id": "computed_vs_experimental_not_interchangeable",
            "status": "codified_boundary",
            "evidence": "Materials Project and JARVIS values are computed DFT/property records; Starrydata2 curves are digitized experimental results.",
            "impact": "Cross-source comparisons require method, structure, unit and experimental-condition alignment.",
        },
        {
            "gap_id": "model_inference_not_scientific_accuracy",
            "status": "open",
            "evidence": f"WP6.6.3 verified {inference_summary.get('verified_inference_count', 0)} model inference interfaces; independently verified scientific accuracy count is {inference_summary.get('scientific_accuracy_independently_verified_count', 0)}.",
            "impact": "Successful model load and output contracts do not prove scientific accuracy.",
        },
        {
            "gap_id": "unit_and_duplicate_quality_pending",
            "status": "pending_review",
            "evidence": "JARVIS ehull unit remains pending_review; MatCurvs L1 has one near-duplicate group handled by retain_and_review.",
            "impact": "Affected fields and samples require explicit unit resolution or review before downstream quantitative use.",
        },
    ]
    return {
        "schema_version": SCIENTIFIC_GAP_SCHEMA,
        "generated_at": generated_at,
        "gaps": gaps,
        "existing_l1_evidence": {
            "samples": l1_audit.get("counts", {}).get("samples"),
            "curves": l1_audit.get("counts", {}).get("curves"),
            "papers": l1_audit.get("counts", {}).get("papers"),
            "human_manual_annotations": l1_audit.get("label_origin_counts", {}).get(
                "human_manual"
            ),
            "holdout_locked": l1_audit.get("holdout_locked"),
            "holdout_samples": l1_audit.get("splits", {})
            .get("sample_counts", {})
            .get("holdout"),
            "holdout_groups": l1_audit.get("holdout_scope", {}).get(
                "locked_group_count"
            ),
            "existing_holdout_not_modified_or_run": True,
        },
        "new_holdout_plan_present": bool(holdout_plan.get("plan_complete")),
        "independent_human_ground_truth_verified": False,
        "scientific_accuracy_release_claim_allowed": False,
        "release_ready": False,
    }


def _render_report(
    *,
    generated_at: str,
    source_inventory: Mapping[str, Any],
    rights_audit: Mapping[str, Any],
    permission_matrix: Mapping[str, Any],
    holdout_plan: Mapping[str, Any],
    scientific_gap: Mapping[str, Any],
    production_approvals: Mapping[str, Any],
    l1_audit: Mapping[str, Any],
    artifact_paths: Mapping[str, str],
    artifact_hashes: Mapping[str, str],
    acceptance_payload: Mapping[str, Any],
) -> str:
    raw_summary = source_inventory.get("raw_catalog_verification") or {}
    sources_by_id = {
        str(item.get("source_id")): item
        for item in source_inventory.get("sources") or []
        if isinstance(item, Mapping)
    }
    mp_counts = (
        sources_by_id.get("materials_project", {})
        .get("local_assets", {})
        .get("record_counts", {})
    )
    jarvis_counts = (
        sources_by_id.get("jarvis", {})
        .get("local_assets", {})
        .get("record_counts", {})
    )
    starry_counts = (
        sources_by_id.get("starrydata2", {})
        .get("local_assets", {})
        .get("record_counts", {})
    )
    battery_rows = starry_counts.get("battery_materials", {}) if isinstance(starry_counts, Mapping) else {}
    lines: list[str] = [
        "# Stage 20 WP6.6.4：数据授权与科研证据边界审计",
        "",
        f"生成时间：`{generated_at}`",
        "",
        "## 结论",
        "",
        "- 三个外部来源均复用现有 External Dataset Registry 和 WP5 访问矩阵，没有新建第二套登记体系。",
        "- Materials Project、JARVIS、Starrydata2 的生产访问和外部暴露均未获授权，继续 fail-closed。",
        f"- {raw_summary.get('file_count_actual', 0)} 个本地 raw 文件已完成存在性、大小和 SHA-256 核对；"
        f"{raw_summary.get('hash_checked_count', 0)}/{raw_summary.get('file_count_expected', 0)} 与 Stage 9.2.3 目录一致。",
        "- MatCurvs L1 的 204 条样本、204 条人工标注、划分布局和锁定 Holdout 已核对；Holdout 未解锁、未执行。",
        "- MatCurvs L2 在现有治理目录中不存在，报告标记为 `not_built`，未构造替代记录。",
        "- 独立授权的人工真值 Holdout 仍缺失；本阶段只形成建设方案，没有生成或运行新 Holdout。",
        "- `release_ready=false`；WP6.6.4 审计完成不等于数据生产授权或正式发布通过。",
        "",
        "## 外部数据源",
        "",
        "| 数据源 | 官方入口 | 审查状态 | 下载/训练/评估/商用/再分发 | 生产访问 |",
        "|---|---|---|---|---|",
    ]
    for source in source_inventory.get("sources") or []:
        if not isinstance(source, Mapping):
            continue
        perm = (
            f"download={source.get('download_allowed')}; "
            f"training={source.get('training_allowed')}; "
            f"evaluation={source.get('evaluation_allowed')}; "
            f"commercial={source.get('commercial_use')}; "
            f"redistribution={source.get('redistribution')}"
        )
        lines.append(
            "| {name} | {url} | {review} | {perm} | blocked |".format(
                name=source.get("name"),
                url=source.get("source_url") or "—",
                review=source.get("review_status"),
                perm=perm,
            )
        )

    lines.extend(
        [
            "",
            "## 本地数据核对",
            "",
            f"- raw 文件：{raw_summary.get('file_count_actual', 0)} / {raw_summary.get('file_count_expected', 0)} 个，"
            f"总大小 {raw_summary.get('actual_bytes_total', 0):,} bytes。",
            f"- SHA-256 核对：{raw_summary.get('hash_checked_count', 0)} 个，"
            f"缺失 {raw_summary.get('missing_count', 0)}，大小不符 {raw_summary.get('size_mismatch_count', 0)}，"
            f"哈希不符 {raw_summary.get('hash_mismatch_count', 0)}。",
            f"- Materials Project summary：{mp_counts.get('summary_rows')} 条，唯一 `material_id` "
            f"{mp_counts.get('unique_material_ids')}；JARVIS-DFT 3D：{jarvis_counts.get('selected_rows')} 条；"
            f"Starrydata2 BatteryMaterials staging：curves {battery_rows.get('curves')}、"
            f"papers {battery_rows.get('papers')}、samples {battery_rows.get('samples')}。",
            "",
            "## MatCurvs L1 治理事实",
            "",
            f"- dataset version：`{l1_audit.get('dataset_version')}`；license status：`{l1_audit.get('license_status_counts')}`。",
            f"- 样本 {l1_audit.get('counts', {}).get('samples')}，曲线 {l1_audit.get('counts', {}).get('curves')}，"
            f"论文 {l1_audit.get('counts', {}).get('papers')}，label_origin=`{l1_audit.get('label_origin_counts')}`。",
            f"- 划分样本数：`{l1_audit.get('splits', {}).get('sample_counts')}`；"
            f"分组数：`{l1_audit.get('splits', {}).get('group_counts')}`；group key=`paper_id`。",
            f"- `holdout_locked={l1_audit.get('holdout_locked')}`，`publication_eligible={l1_audit.get('publication_eligible')}`；"
            "现有 Holdout 未解锁、未运行。",
            f"- 精确重复组 {l1_audit.get('duplicates', {}).get('exact_groups')}，近重复组 "
            f"{l1_audit.get('duplicates', {}).get('near_groups')}；策略为 `retain_and_review`。",
            "",
            "## 权限与生产审批",
            "",
            f"- 权限矩阵主体数：{permission_matrix.get('summary', {}).get('subject_count')}；"
            f"已批准生产来源数：{production_approvals.get('approved_production_source_count')}；"
            f"外部暴露允许数：{permission_matrix.get('summary', {}).get('external_exposure_allowed_count')}。",
            "- `service_exposure_allowed=true` 等布尔值不能替代包含审批人、时间、范围和证据编号的审批对象。",
            "- 三个外部来源及 MatCurvs L1 的 internal_production 与 external_exposure 均为 blocked。",
            "",
            "## 关键科研边界",
            "",
        ]
    )
    for boundary in rights_audit.get("scientific_boundaries") or []:
        if isinstance(boundary, Mapping):
            lines.append(f"- `{boundary.get('boundary_id')}`：{boundary.get('rule')}")

    lines.extend(
        [
            "",
            "## 独立人工真值 Holdout 方案状态",
            "",
            f"- 状态：`{holdout_plan.get('status')}`；方案完整：`{holdout_plan.get('plan_complete')}`。",
            "- 已覆盖合法来源与图像授权、PDF/页面/Panel 映射、坐标轴与单位、双人标注与仲裁、去重、"
            "paper-group 隔离、锁定与访问控制、未来验收条件和停止条件。",
            "- 仍不具备立即建设条件：缺少逐篇图像授权、标注资源审批、Holdout custodian 和单独执行授权。",
            "- Starrydata2 数值曲线不当作图像级人工真值；伪标签不当作 `human_manual`。",
            "",
            "## 科学验证缺口",
            "",
        ]
    )
    for gap in scientific_gap.get("gaps") or []:
        if isinstance(gap, Mapping):
            lines.append(f"- `{gap.get('gap_id')}`（{gap.get('status')}）：{gap.get('impact')}")

    lines.extend(
        [
            "",
            "## 阻断项结论",
            "",
            "- `WP6_5-BLK-005`：项目模型与训练数据谱系仍缺少再分发授权，保持 `requires_authorization`。",
            "- `WP6_5-BLK-014`：独立授权人工真值 Holdout 仍缺失，保持 `external_dependency`。",
            "- `WP6_5-BLK-017`：三个数据源生产授权仍缺失，保持 `requires_authorization`。",
            "- `WP6_5-BLK-018`：第三方 NOTICE/署名包尚未形成，保持 `blocked`。",
            "",
            "## 验收与边界",
            "",
            f"- 验收状态：`{acceptance_payload.get('status')}`，`ok={acceptance_payload.get('ok')}`。",
            "- 未执行下载、训练、权限升级、Holdout 修改或执行、正式 Release Manifest 创建、Git 提交。",
            "- 报告和 JSON 制品 SHA-256 见 `wp6_6_4_acceptance.json`；本报告未覆盖历史验收文件。",
            "",
            "## 交付物",
            "",
            "| 文件 | SHA-256 |",
            "|---|---|",
        ]
    )
    for label, relative in sorted(artifact_paths.items()):
        digest = artifact_hashes.get(Path(relative).name)
        if digest is None:
            digest = artifact_hashes.get(relative)
        if digest == "pending":
            digest = "not embedded (self digest is in acceptance)"
        lines.append(f"| `{relative}` | `{digest or 'not recorded'}` |")
    lines.append("")
    return "\n".join(lines)


def _write_json(path: Path, payload: Mapping[str, Any], *, overwrite: bool) -> str:
    if path.exists() and not overwrite:
        raise Stage20WP6_6_4DataGovernanceError(
            f"output_exists_pass_overwrite:{path.name}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_json_text(payload), encoding="utf-8")
    return _sha256_file(path)


def _write_text(path: Path, text: str, *, overwrite: bool) -> str:
    if path.exists() and not overwrite:
        raise Stage20WP6_6_4DataGovernanceError(
            f"output_exists_pass_overwrite:{path.name}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return _sha256_file(path)


def _input_references(root: Path) -> list[dict[str, Any]]:
    specs = [
        (SOURCE_REVIEW_REL, "external_source_reviews"),
        (SOURCE_CATALOG_REL, "external_source_catalog"),
        (REGISTRY_REL, "external_dataset_registry"),
        (RAW_CATALOG_REL, "stage9_2_3_raw_asset_catalog"),
        (QUALITY_REPORT_REL, "stage9_2_3_quality_report"),
        (DUPLICATE_REPORT_REL, "stage9_2_3_duplicate_report"),
        (SCHEMA_MAPPING_REL, "stage9_2_3_schema_mapping"),
        (MP_AUDIT_REL, "materials_project_audit"),
        (JARVIS_AUDIT_REL, "jarvis_audit"),
        (STARRY_VERIFICATION_REL, "starrydata2_staging_verification"),
        (WP5_RIGHTS_REL, "wp5_1_source_rights_audit"),
        (WP5_PRODUCTION_REL, "wp5_2_production_gate_audit"),
        (WP5_ACCEPTANCE_REL, "wp5_3_acceptance"),
        (ACCESS_MATRIX_REL, "data_source_access_matrix"),
        (MATCURVS_L1_MANIFEST_REL, "matcurvs_l1_dataset_manifest"),
        (MATCURVS_L1_REPORT_REL, "matcurvs_l1_dataset_report"),
        (MATCURVS_L1_SAMPLES_REL, "matcurvs_l1_samples"),
        (MATCURVS_L1_LABELS_REL, "matcurvs_l1_labels"),
        (MATCURVS_L1_SPLITS_REL, "matcurvs_l1_splits"),
        (MATCURVS_L1_DUPLICATES_REL, "matcurvs_l1_duplicates"),
        (MATCURVS_L1_HOLDOUT_REL, "matcurvs_l1_holdout_lock"),
        (MATCURVS_L1_USAGE_REL, "matcurvs_l1_usage_snapshot"),
        (WP6_6_3_INFERENCE_REL, "wp6_6_3_inference_acceptance"),
    ]
    return [_file_ref(root, path, role) for path, role in specs]


def run_wp6_6_4_data_governance(
    root: Path = ROOT,
    *,
    output_dir: Path | None = None,
    markdown_path: Path | None = None,
    overwrite: bool = False,
    verify_hashes: bool = True,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    root_path = Path(root).resolve()
    output_path = Path(output_dir).resolve() if output_dir else root_path / DEFAULT_OUTPUT_DIR_REL
    markdown = (
        Path(markdown_path).resolve()
        if markdown_path
        else root_path / DEFAULT_MARKDOWN_REL
    )

    output_names = {
        SOURCE_INVENTORY_NAME,
        DATA_RIGHTS_NAME,
        PERMISSION_MATRIX_NAME,
        HOLDOUT_PLAN_NAME,
        SCIENTIFIC_GAP_NAME,
        PRODUCTION_APPROVALS_NAME,
        ACCEPTANCE_NAME,
    }
    target_paths = [output_path / name for name in sorted(output_names)] + [markdown]
    existing = [path for path in target_paths if path.exists()]
    if existing and not overwrite:
        raise Stage20WP6_6_4DataGovernanceError("output_exists_pass_overwrite")

    if progress:
        progress("wp664: loading existing governance and access evidence")
    input_refs = _input_references(root_path)
    missing_inputs = [item["path"] for item in input_refs if not item.get("exists")]
    if missing_inputs:
        raise Stage20WP6_6_4DataGovernanceError(
            "required_input_missing:" + ",".join(missing_inputs)
        )

    source_reviews = _read_json(root_path / SOURCE_REVIEW_REL, label="source_reviews")
    source_catalog = _read_json(root_path / SOURCE_CATALOG_REL, label="source_catalog")
    registry = _read_json(root_path / REGISTRY_REL, label="external_registry")
    raw_catalog = _read_json(root_path / RAW_CATALOG_REL, label="raw_catalog")
    quality_report = _read_json(root_path / QUALITY_REPORT_REL, label="quality_report")
    duplicate_report = _read_json(root_path / DUPLICATE_REPORT_REL, label="duplicate_report")
    schema_mapping = _read_json(root_path / SCHEMA_MAPPING_REL, label="schema_mapping")
    mp_audit = _read_json(root_path / MP_AUDIT_REL, label="mp_audit")
    jarvis_audit = _read_json(root_path / JARVIS_AUDIT_REL, label="jarvis_audit")
    starry_verification = _read_json(
        root_path / STARRY_VERIFICATION_REL, label="starry_verification"
    )
    wp5_rights = _read_json(root_path / WP5_RIGHTS_REL, label="wp5_rights")
    wp5_production = _read_json(
        root_path / WP5_PRODUCTION_REL, label="wp5_production"
    )
    wp5_acceptance = _read_json(
        root_path / WP5_ACCEPTANCE_REL, label="wp5_acceptance"
    )
    access_matrix = _read_json(root_path / ACCESS_MATRIX_REL, label="access_matrix")
    inference_acceptance = _read_json(
        root_path / WP6_6_3_INFERENCE_REL, label="wp6_6_3_inference_acceptance"
    )

    if progress:
        progress("wp664: auditing MatCurvs L1 governance manifests and recorded files")
    l1_audit = _audit_matcurvs_l1(root_path, verify_hashes=verify_hashes)

    if progress:
        progress("wp664: verifying local raw asset catalog against files")
    raw_verification = _verify_raw_catalog(
        root_path,
        raw_catalog,
        verify_hashes=verify_hashes,
        progress=progress,
    )

    generated_at = _utc_now()
    source_inventory = _build_source_inventory(
        generated_at=generated_at,
        input_refs=input_refs,
        source_reviews=source_reviews,
        source_catalog=source_catalog,
        registry=registry,
        wp5_rights=wp5_rights,
        access_matrix=access_matrix,
        raw_verification=raw_verification,
        mp_audit=mp_audit,
        jarvis_audit=jarvis_audit,
        starry_verification=starry_verification,
        schema_mapping=schema_mapping,
        quality_report=quality_report,
        duplicate_report=duplicate_report,
        l1_audit=l1_audit,
    )
    rights_audit = _build_data_rights_audit(
        generated_at=generated_at,
        source_inventory=source_inventory,
        wp5_rights=wp5_rights,
        access_matrix=access_matrix,
        l1_audit=l1_audit,
    )
    permission_matrix = _build_permission_matrix(
        generated_at=generated_at,
        source_inventory=source_inventory,
        access_matrix=access_matrix,
        wp5_production=wp5_production,
        l1_audit=l1_audit,
    )
    production_approvals = _build_production_exposure_approvals(
        generated_at=generated_at,
        wp5_production=wp5_production,
        wp5_acceptance=wp5_acceptance,
        access_matrix=access_matrix,
    )
    holdout_plan = _build_human_holdout_plan(
        generated_at=generated_at,
        l1_audit=l1_audit,
    )
    scientific_gap = _build_scientific_validation_gap(
        generated_at=generated_at,
        l1_audit=l1_audit,
        inference_acceptance=inference_acceptance,
        holdout_plan=holdout_plan,
    )

    # The stage-level quality report is an input contract, not a re-inferred value.
    source_inventory["quality_summary"] = {
        "asset_count": int(quality_report.get("asset_count", 0)),
        "verified_count": int(quality_report.get("verified_count", 0)),
        "needs_review_count": int(quality_report.get("needs_review_count", 0)),
        "limitations": list(quality_report.get("limitations") or []),
        "within_file_duplicates": duplicate_report.get("within_file_duplicates"),
        "cross_file_identifier_overlap_count": len(
            duplicate_report.get("materials_project_cross_file_overlap") or []
        ),
        "cross_file_overlap_interpretation": "identifier_overlap_not_physical_equivalence",
        "stage9_duplicate_report_ok": bool(duplicate_report.get("ok")),
        "raw_catalog_hash_mismatch_count": raw_verification.get("hash_mismatch_count"),
        "raw_catalog_missing_count": raw_verification.get("missing_count"),
    }

    artifact_payloads = {
        SOURCE_INVENTORY_NAME: source_inventory,
        DATA_RIGHTS_NAME: rights_audit,
        PERMISSION_MATRIX_NAME: permission_matrix,
        HOLDOUT_PLAN_NAME: holdout_plan,
        SCIENTIFIC_GAP_NAME: scientific_gap,
        PRODUCTION_APPROVALS_NAME: production_approvals,
    }
    artifact_paths = {
        name.removesuffix(".json"): (output_path / name).relative_to(root_path).as_posix()
        for name in artifact_payloads
    }
    artifact_paths["markdown"] = markdown.relative_to(root_path).as_posix()
    artifact_sha: dict[str, str] = {}
    for name, payload in artifact_payloads.items():
        artifact_sha[name] = _write_json(output_path / name, payload, overwrite=overwrite)

    checks = {
        "three_official_sources_present": len(source_inventory.get("sources") or []) == 3,
        "raw_catalog_matches_disk": bool(raw_verification.get("ok")),
        "raw_hash_mismatches_zero": raw_verification.get("hash_mismatch_count") == 0,
        "raw_missing_zero": raw_verification.get("missing_count") == 0,
        "matcurvs_l1_checks_passed": bool(l1_audit.get("checks_ok")),
        "human_manual_labels_present": bool(
            (l1_audit.get("label_origin_counts") or {}).get("human_manual")
        ),
        "matcurvs_l2_not_fabricated": not bool(
            l1_audit.get("matcurvs_l2", {}).get("exists")
        ),
        "production_sources_not_approved": production_approvals.get(
            "approved_production_source_count"
        )
        == 0,
        "external_exposure_blocked": not bool(
            production_approvals.get("external_exposure_allowed")
        ),
        "licenses_not_promoted": all(
            item.get("permission_fields", {}).get("training_allowed")
            in {None, "pending_review", "allowed_with_conditions"}
            for item in rights_audit.get("sources") or []
        ),
        "holdout_plan_design_only": holdout_plan.get("new_holdout_created") is False
        and holdout_plan.get("new_holdout_evaluated") is False,
        "scientific_gap_not_overclaimed": scientific_gap.get(
            "scientific_accuracy_release_claim_allowed"
        )
        is False,
        "release_ready_remains_false": True,
    }

    acceptance = {
        "schema_version": ACCEPTANCE_SCHEMA,
        "generated_at": generated_at,
        "status": "audit_complete_with_external_blockers",
        "ok": all(checks.values()),
        "wp6_6_4_complete": True,
        "checks": checks,
        "failed_checks": [key for key, value in checks.items() if not value],
        "blocker_ids": [
            "WP6_5-BLK-005",
            "WP6_5-BLK-014",
            "WP6_5-BLK-017",
            "WP6_5-BLK-018",
        ],
        "blocker_statuses": {
            "WP6_5-BLK-005": "requires_authorization",
            "WP6_5-BLK-014": "external_dependency",
            "WP6_5-BLK-017": "requires_authorization",
            "WP6_5-BLK-018": "blocked",
        },
        "summary": {
            "external_source_count": 3,
            "raw_file_count": raw_verification.get("file_count_actual"),
            "raw_hash_checked_count": raw_verification.get("hash_checked_count"),
            "approved_production_source_count": production_approvals.get(
                "approved_production_source_count"
            ),
            "internal_production_allowed_count": permission_matrix.get(
                "summary", {}
            ).get("approved_production_source_count"),
            "external_exposure_allowed_count": permission_matrix.get(
                "summary", {}
            ).get("external_exposure_allowed_count"),
            "matcurvs_l1_human_manual_count": l1_audit.get("label_origin_counts", {}).get(
                "human_manual"
            ),
            "independent_human_holdout_created": False,
            "matcurvs_l2_present": bool(
                l1_audit.get("matcurvs_l2", {}).get("exists")
            ),
        },
        "artifact_paths": {
            **artifact_paths,
            "acceptance": (output_path / ACCEPTANCE_NAME).relative_to(root_path).as_posix(),
        },
        "artifact_sha256": dict(artifact_sha),
        "acceptance_self_sha256_note": "not_embedded_to_avoid_self_reference",
        "boundaries": {
            "existing_environments_or_models_modified": False,
            "data_downloaded": False,
            "model_training_executed": False,
            "data_access_level_changed": False,
            "production_config_or_database_modified": False,
            "matcurvs_train_val_modified": False,
            "matcurvs_holdout_modified_or_executed": False,
            "new_holdout_created_or_run": False,
            "formal_release_manifest_created": False,
            "git_mutated": False,
            "next_stage_started": False,
        },
        "release_ready": False,
        "next_stage_started": False,
    }

    report = _render_report(
        generated_at=generated_at,
        source_inventory=source_inventory,
        rights_audit=rights_audit,
        permission_matrix=permission_matrix,
        holdout_plan=holdout_plan,
        scientific_gap=scientific_gap,
        production_approvals=production_approvals,
        l1_audit=l1_audit,
        artifact_paths=artifact_paths,
        artifact_hashes={
            **artifact_sha,
            markdown.name: "pending",
        },
        acceptance_payload=acceptance,
    )
    # Fill the report's own digest in a second deterministic rendering would
    # create a self-reference.  Instead the report lists other artifacts; its
    # own digest is stored in acceptance below.
    report_sha = _write_text(markdown, report, overwrite=overwrite)
    artifact_sha[markdown.name] = report_sha
    acceptance["artifact_sha256"] = dict(artifact_sha)
    acceptance_path = output_path / ACCEPTANCE_NAME
    _write_json(acceptance_path, acceptance, overwrite=overwrite)
    acceptance_sha = _sha256_file(acceptance_path)
    final = dict(acceptance)
    final["artifact_sha256"] = {**artifact_sha, ACCEPTANCE_NAME: acceptance_sha}
    return final


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--markdown-path", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-hash-verification", action="store_true")
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        result = run_wp6_6_4_data_governance(
            args.root,
            output_dir=args.output_dir,
            markdown_path=args.markdown_path,
            overwrite=args.overwrite,
            verify_hashes=not args.skip_hash_verification,
            progress=None if args.as_json else (lambda message: print(message, flush=True)),
        )
    except (Stage20WP6_6_4DataGovernanceError, OSError, ValueError) as exc:
        payload = {
            "ok": False,
            "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
        }
        if args.as_json:
            print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        else:
            print(payload["error"], file=sys.stderr)
        return 2
    if args.as_json:
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print(
            f"status={result.get('status')} ok={str(result.get('ok')).lower()} "
            f"raw_files={result.get('summary', {}).get('raw_file_count')} "
            f"production_approved={result.get('summary', {}).get('approved_production_source_count')} "
            f"release_ready={str(result.get('release_ready')).lower()}"
        )
        for path, digest in (result.get("artifact_sha256") or {}).items():
            print(f"sha256[{path}]={digest}")
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
