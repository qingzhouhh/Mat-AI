"""Stage 9 data-asset inventory and external source registry.

The module records what exists, where it came from, and what still needs
review.  It deliberately performs no downloads and never treats a catalog
entry or a directory name as evidence that data has been licensed or ingested.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timezone
import csv
import json
import math
from pathlib import Path
import re
from typing import Any

from matcurvs_patch.data_governance.contracts import (
    read_json,
    sha256_file,
    stable_sha256,
    write_json,
)
from matcurvs_patch.data_governance.licenses import get_license_record


EXTERNAL_SOURCE_CATALOG_SCHEMA = "mat-ai/external-source-catalog/v1"
EXTERNAL_DATASET_REGISTRY_SCHEMA = "mat-ai/external-dataset-registry/v1"
LOCAL_ASSET_INVENTORY_SCHEMA = "mat-ai/local-data-asset-inventory/v1"
STAGE9_REPORT_SCHEMA = "mat-ai/stage9-acceptance/v1"
STAGE9_SCHEMA_VERSION = "1.0.0"

REPORT_FILENAMES = {
    "dataset_registry_report": "dataset_registry_report.json",
    "license_audit": "license_audit.json",
    "dataset_quality_report": "dataset_quality_report.json",
    "duplicate_report": "duplicate_report.json",
    "schema_mapping_report": "schema_mapping_report.json",
}

_MANIFEST_NAMES = (
    "dataset_manifest.json",
    "dataset_report.json",
    "manifest.json",
    "metadata.json",
)
_FORMULA_RE = re.compile(r"^[A-Z][A-Za-z0-9().+\-]*$")
_MAX_SCAN_FILE_BYTES = 8 * 1024 * 1024
_MAX_SCAN_FILES_PER_ASSET = 200
_IDENTITY_FIELDS = ("sample_id", "material_id", "curve_id", "spectrum_id", "id")

_SCHEMA_REQUIRED_FIELDS: dict[str, tuple[str, ...]] = {
    "CrystalStructureRecord": (
        "material_id",
        "formula",
        "elements",
        "space_group",
        "lattice_parameters",
        "atomic_sites",
        "structure_file",
        "structure_format",
        "source",
        "source_version",
        "license",
    ),
    "MaterialPropertyRecord": (
        "material_id",
        "property_name",
        "property_value",
        "unit",
        "source",
        "source_version",
    ),
    "MaterialCurveRecord": (
        "curve_id",
        "material_id",
        "property_name",
        "x_axis",
        "y_axis",
        "unit",
        "curve_points",
        "source",
    ),
    "SpectrumRecord": (
        "spectrum_id",
        "material_id",
        "spectrum_type",
        "x_axis",
        "y_axis",
        "unit",
        "source",
        "source_version",
    ),
}


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _text(value: Any) -> str:
    return str(value or "").strip()


def validate_source_catalog(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a declarative source catalog without resolving its URLs."""
    errors: list[str] = []
    warnings: list[str] = []
    if not isinstance(payload, Mapping):
        return {"ok": False, "errors": ["catalog root must be an object"], "warnings": [], "sources": []}
    if payload.get("schema_version") != EXTERNAL_SOURCE_CATALOG_SCHEMA:
        errors.append("catalog schema_version is invalid")
    policy = payload.get("policy")
    if not isinstance(policy, Mapping):
        errors.append("catalog policy must be an object")
    elif policy.get("download_enabled") is not False:
        errors.append("catalog must declare download_enabled=false")
    raw_sources = payload.get("sources")
    if not isinstance(raw_sources, list) or not raw_sources:
        errors.append("catalog sources must be a non-empty list")
        raw_sources = []

    seen: set[str] = set()
    sources: list[dict[str, Any]] = []
    for index, raw in enumerate(raw_sources):
        prefix = f"sources[{index}]"
        if not isinstance(raw, Mapping):
            errors.append(f"{prefix} must be an object")
            continue
        dataset_id = _text(raw.get("dataset_id"))
        if not dataset_id:
            errors.append(f"{prefix}.dataset_id is required")
        elif dataset_id in seen:
            errors.append(f"duplicate dataset_id: {dataset_id}")
        seen.add(dataset_id)
        priority = raw.get("priority")
        if isinstance(priority, bool) or not isinstance(priority, int) or priority not in {1, 2, 3, 4}:
            errors.append(f"{prefix}.priority must be an integer from 1 to 4")
        if not _text(raw.get("dataset_name")):
            errors.append(f"{prefix}.dataset_name is required")
        if not _text(raw.get("domain")):
            errors.append(f"{prefix}.domain is required")
        task_type = raw.get("task_type")
        if not isinstance(task_type, list) or not task_type or not all(_text(item) for item in task_type):
            errors.append(f"{prefix}.task_type must be a non-empty string list")
        if not isinstance(raw.get("access_controlled"), bool):
            errors.append(f"{prefix}.access_controlled must be boolean")
        if _text(raw.get("license_status")) not in {
            "review_required",
            "public_open",
            "access_controlled",
            "project_generated",
            "unknown",
        }:
            errors.append(f"{prefix}.license_status is invalid")
        if _text(raw.get("ingestion_status")) not in {
            "not_downloaded",
            "local_snapshot_present",
            "audited",
            "rejected",
        }:
            errors.append(f"{prefix}.ingestion_status is invalid")
        if _text(raw.get("license_status")) in {"review_required", "unknown"}:
            warnings.append(f"license review required: {dataset_id or prefix}")
        sources.append({
            **dict(raw),
            "dataset_id": dataset_id,
            "dataset_name": _text(raw.get("dataset_name")),
            "source_url": _text(raw.get("source_url")) or None,
            "organization": _text(raw.get("organization")) or None,
            "domain": _text(raw.get("domain")),
            "task_type": sorted({_text(item) for item in task_type}) if isinstance(task_type, list) else [],
            "fields": sorted({_text(item) for item in (raw.get("fields") or []) if _text(item)}),
        })
    return {
        "ok": not errors,
        "errors": errors,
        "warnings": warnings,
        "sources": sources,
        "download_enabled": False,
    }


def _safe_dataset_slug(relative: str) -> str:
    slug = relative.strip("/").replace("/", "__")
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", slug)


def _iter_asset_roots(project_root: Path) -> Iterable[Path]:
    configured = (
        project_root / "data" / "datasets",
        project_root / "data" / "literature",
        project_root / "data" / "governance",
        project_root / "data" / "model_datasets",
        project_root / "data" / "synthetic",
        project_root / "data" / "external" / "raw",
    )
    for base in configured:
        if not base.is_dir():
            continue
        for child in sorted(base.iterdir(), key=lambda item: item.name):
            if child.name.startswith(".") or child.name in {"__pycache__", "__MACOSX"}:
                continue
            if child.is_file() or child.is_dir():
                yield child


def _classify_asset(root: Path, path: Path) -> tuple[str, str | None]:
    relative = path.relative_to(root).as_posix().lower()
    name = path.name.lower()
    if any(token in relative for token in ("/cod", "crystal", "cif")) or name.endswith(".cif"):
        return "crystal_structure", "CrystalStructureRecord"
    if any(token in relative for token in ("matcurvs", "chart", "curve", "synthetic")):
        return "material_curve", "MaterialCurveRecord"
    if "spectrum" in relative or "spectr" in relative or "raman" in relative or "xps" in relative:
        return "spectrum", "SpectrumRecord"
    if any(token in relative for token in ("bandgap", "formation-energy", "property", "science-materials")):
        return "material_property", "MaterialPropertyRecord"
    if any(token in relative for token in ("literature", "papers", "materialsqa", "chinese-materials", "corpus", "knowledge")):
        return "literature_knowledge", None
    return "unclassified", None


def _source_hint(relative: str) -> str:
    lowered = relative.lower()
    mappings = (
        ("matcurvs", "matcurvs_l1"),
        ("synthetic", "project_synthetic"),
        ("/cod", "cod"),
        ("materialsqa", "materialsqa"),
        ("chinese-materials", "chinese_materials"),
        ("bandgap", "bandgap"),
        ("science-materials", "science_materials"),
        ("starry", "starrydata2"),
        ("materials_project", "materials_project"),
    )
    for marker, source in mappings:
        if marker in lowered:
            return source
    return "unknown"


def _walk_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    files: list[Path] = []
    for child in path.rglob("*"):
        if not child.is_file():
            continue
        if any(part.startswith(".") or part == "__MACOSX" for part in child.relative_to(path).parts):
            continue
        files.append(child)
    return sorted(files, key=lambda item: item.as_posix())


def _manifest_files(path: Path, files: Sequence[Path]) -> list[Path]:
    if path.is_file():
        return [path] if path.name in _MANIFEST_NAMES else []
    candidates = [item for item in files if item.name in _MANIFEST_NAMES]
    depth_limited = [
        item for item in candidates
        if len(item.relative_to(path).parts) <= 3
    ]
    return sorted(depth_limited, key=lambda item: item.as_posix())[:20]


def _manifest_metadata(path: Path, manifests: Sequence[Path]) -> tuple[int | None, list[str]]:
    record_count: int | None = None
    fields: list[str] = []
    for manifest in manifests[:4]:
        if manifest.stat().st_size > _MAX_SCAN_FILE_BYTES:
            continue
        try:
            if manifest.suffix.lower() == ".json":
                payload = read_json(manifest)
            else:
                continue
        except (OSError, ValueError):
            continue
        if not isinstance(payload, Mapping):
            continue
        for key in ("record_count", "sample_count", "row_count", "rows", "count"):
            value = payload.get(key)
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                record_count = value if record_count is None else max(record_count, value)
                break
        raw_fields = payload.get("field_schema") or payload.get("fields") or payload.get("columns")
        if isinstance(raw_fields, Mapping):
            fields.extend(str(name) for name in raw_fields)
        elif isinstance(raw_fields, list):
            fields.extend(str(name) for name in raw_fields if _text(name))
    return record_count, sorted(set(fields))


def _count_records_single_file(path: Path) -> tuple[int | None, list[str]]:
    if not path.is_file() or path.stat().st_size > _MAX_SCAN_FILE_BYTES:
        return None, []
    suffix = path.suffix.lower()
    try:
        if suffix == ".jsonl":
            count = 0
            fields: set[str] = set()
            with path.open("r", encoding="utf-8", errors="replace") as handle:
                for line_number, line in enumerate(handle):
                    if line_number >= _MAX_SCAN_FILES_PER_ASSET * 5:
                        break
                    if not line.strip():
                        continue
                    count += 1
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(row, Mapping) and len(fields) < 100:
                        fields.update(str(key) for key in row)
            return count, sorted(fields)
        if suffix == ".csv":
            with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
                reader = csv.reader(handle)
                header = next(reader, [])
                count = sum(1 for row in reader if row)
            return count, [str(name) for name in header if _text(name)]
        if suffix == ".json":
            payload = read_json(path)
            if isinstance(payload, list):
                fields = sorted({str(key) for row in payload[:50] if isinstance(row, Mapping) for key in row})
                return len(payload), fields
            if isinstance(payload, Mapping):
                return None, sorted(str(key) for key in payload)[:100]
    except (OSError, ValueError, csv.Error):
        return None, []
    return None, []


def _identity_duplicates(root: Path, files: Sequence[Path]) -> dict[str, Any]:
    scanned = 0
    skipped = 0
    duplicates: list[dict[str, Any]] = []
    for path in files:
        suffix = path.suffix.lower()
        if suffix not in {".jsonl", ".csv", ".json"}:
            continue
        if scanned >= _MAX_SCAN_FILES_PER_ASSET:
            skipped += 1
            continue
        if path.stat().st_size > _MAX_SCAN_FILE_BYTES:
            skipped += 1
            continue
        scanned += 1
        values: list[tuple[str, str]] = []
        try:
            if suffix == ".jsonl":
                with path.open("r", encoding="utf-8", errors="replace") as handle:
                    for line in handle:
                        if not line.strip():
                            continue
                        row = json.loads(line)
                        if isinstance(row, Mapping):
                            for key in _IDENTITY_FIELDS:
                                value = _text(row.get(key))
                                if value:
                                    values.append((key, value))
            elif suffix == ".csv":
                with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
                    reader = csv.DictReader(handle)
                    for row in reader:
                        for key in _IDENTITY_FIELDS:
                            value = _text(row.get(key))
                            if value:
                                values.append((key, value))
            else:
                payload = read_json(path)
                rows = payload if isinstance(payload, list) else payload.get("records") if isinstance(payload, Mapping) else []
                if isinstance(rows, list):
                    for row in rows:
                        if not isinstance(row, Mapping):
                            continue
                        for key in _IDENTITY_FIELDS:
                            value = _text(row.get(key))
                            if value:
                                values.append((key, value))
        except (OSError, ValueError, json.JSONDecodeError, csv.Error):
            skipped += 1
            continue
        counts = Counter(values)
        for (key, value), occurrences in sorted(counts.items()):
            if occurrences > 1:
                duplicates.append({
                    "file": path.relative_to(root).as_posix(),
                    "identity_field": key,
                    "identity_value": value,
                    "occurrences": occurrences,
                    "scope": "identifier_only_not_physical_equivalence",
                })
                if len(duplicates) >= 100:
                    break
        if len(duplicates) >= 100:
            break
    return {
        "scanned_files": scanned,
        "skipped_files": skipped,
        "duplicate_identities": duplicates[:100],
        "truncated": len(duplicates) >= 100,
        "note": "Repeated identifiers are flagged for review; differing conditions may be scientifically valid.",
    }


def _record_asset(root: Path, path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    relative = path.relative_to(root).as_posix()
    dataset_id = f"local:{_safe_dataset_slug(relative)}"
    files = _walk_files(path)
    total_bytes = sum(item.stat().st_size for item in files)
    manifests = _manifest_files(path, files)
    manifest_rows = [
        {
            "path": item.relative_to(root).as_posix(),
            "bytes": item.stat().st_size,
            "sha256": sha256_file(item),
        }
        for item in manifests
    ]
    manifest_digest = stable_sha256(manifest_rows) if manifest_rows else None
    single_digest = sha256_file(path) if path.is_file() else None
    kind, target_schema = _classify_asset(root, path)
    source = _source_hint(relative)
    license_record = get_license_record(source)
    manifest_records, manifest_fields = _manifest_metadata(path, manifests)
    single_records, single_fields = _count_records_single_file(path) if path.is_file() else (None, [])
    observed_fields = sorted(set(manifest_fields) | set(single_fields))
    record_count = manifest_records if manifest_records is not None else single_records
    quality_status = (
        "metadata_manifest_verified"
        if manifest_digest
        else "single_file_digest_verified"
        if single_digest
        else "needs_manifest"
    )
    asset = {
        "schema_version": LOCAL_ASSET_INVENTORY_SCHEMA,
        "dataset_id": dataset_id,
        "local_path": relative,
        "asset_kind": kind,
        "target_schema": target_schema,
        "exists": True,
        "file_count": len(files),
        "total_bytes": total_bytes,
        "record_count": record_count,
        "manifest_paths": [item["path"] for item in manifest_rows],
        "manifest_hashes": manifest_rows,
        "manifest_digest": manifest_digest,
        "single_file_sha256": single_digest,
        "content_digest_scope": "manifests" if manifest_digest else "single_file" if single_digest else "missing",
        "source_hint": source,
        "license_status": _text(license_record.get("license_status")) or "unknown",
        "redistribution": _text(license_record.get("redistribution")) or "verification_required",
        "usage_restrictions": _text(license_record.get("notes")),
        "observed_fields": observed_fields,
        "quality_status": quality_status,
        "review_status": "requires_review",
        "notes": "Inventory is metadata-only; scientific validity, units and licenses still require review.",
    }
    duplicates = _identity_duplicates(root, files)
    issue_codes: list[str] = []
    if not manifest_digest and not single_digest:
        issue_codes.append("manifest_and_content_digest_missing")
    if asset["license_status"] in {"unknown", "review_required"}:
        issue_codes.append("license_review_required")
    if target_schema and not observed_fields:
        issue_codes.append("field_schema_not_observed")
    if duplicates["duplicate_identities"]:
        issue_codes.append("duplicate_identities_need_context_review")
    quality = {
        "dataset_id": dataset_id,
        "local_path": relative,
        "target_schema": target_schema,
        "checks": {
            "exists": True,
            "manifest_or_file_digest": bool(manifest_digest or single_digest),
            "license_clear": asset["license_status"] not in {"unknown", "review_required"},
            "field_schema_observed": bool(observed_fields),
            "duplicate_scan_complete": duplicates["skipped_files"] == 0,
        },
        "issue_codes": sorted(issue_codes),
        "quality_status": quality_status,
    }
    return asset, {"quality": quality, "duplicates": duplicates}


def inventory_local_assets(project_root: str | Path) -> dict[str, Any]:
    root = Path(project_root).resolve()
    assets: list[dict[str, Any]] = []
    quality_rows: list[dict[str, Any]] = []
    duplicate_rows: list[dict[str, Any]] = []
    for path in _iter_asset_roots(root):
        asset, extras = _record_asset(root, path)
        assets.append(asset)
        quality_rows.append(extras["quality"])
        duplicate_rows.append({
            "dataset_id": asset["dataset_id"],
            **extras["duplicates"],
        })
    core = {
        "schema_version": LOCAL_ASSET_INVENTORY_SCHEMA,
        "generated_at": _now(),
        "project_root": str(root),
        "asset_count": len(assets),
        "total_bytes": sum(int(item["total_bytes"]) for item in assets),
        "assets": assets,
    }
    core["inventory_digest"] = stable_sha256(core)
    return {
        "inventory": core,
        "quality_rows": quality_rows,
        "duplicate_rows": duplicate_rows,
    }


def register_external_sources(
    catalog_path: str | Path,
    local_inventory: Mapping[str, Any],
) -> dict[str, Any]:
    raw = read_json(catalog_path)
    validation = validate_source_catalog(raw)
    if not validation["ok"]:
        return {
            "schema_version": EXTERNAL_DATASET_REGISTRY_SCHEMA,
            "generated_at": _now(),
            "ok": False,
            "errors": validation["errors"],
            "records": [],
        }
    assets = local_inventory.get("assets") if isinstance(local_inventory, Mapping) else []
    assets = [item for item in (assets or []) if isinstance(item, Mapping)]
    by_source: defaultdict[str, list[str]] = defaultdict(list)
    for asset in assets:
        by_source[str(asset.get("source_hint") or "unknown")].append(str(asset.get("dataset_id") or ""))
    records: list[dict[str, Any]] = []
    for source in validation["sources"]:
        dataset_id = str(source["dataset_id"])
        local_matches = by_source.get(dataset_id, [])
        records.append({
            **source,
            "registry_status": "catalogued_not_downloaded",
            "download_executed": False,
            "license_verified": source.get("license_status") in {"public_open", "project_generated"},
            "local_matching_asset_ids": local_matches,
            "review_status": "requires_review",
            "usage_restrictions": (
                "Do not redistribute or train until source-specific terms and fields are reviewed."
            ),
        })
    core = {
        "schema_version": EXTERNAL_DATASET_REGISTRY_SCHEMA,
        "generated_at": _now(),
        "ok": True,
        "catalog_path": str(Path(catalog_path).resolve()),
        "download_enabled": False,
        "record_count": len(records),
        "records": records,
        "child_schemas": ["CrystalStructureRecord", "MaterialPropertyRecord", "MaterialCurveRecord", "SpectrumRecord"],
        "validation_warnings": validation["warnings"],
    }
    core["registry_digest"] = stable_sha256(core)
    return core


def _build_schema_mapping(assets: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for asset in assets:
        target = asset.get("target_schema")
        observed = set(str(item) for item in (asset.get("observed_fields") or []))
        required = _SCHEMA_REQUIRED_FIELDS.get(str(target), ()) if target else ()
        missing = [field for field in required if field not in observed]
        rows.append({
            "dataset_id": asset.get("dataset_id"),
            "local_path": asset.get("local_path"),
            "asset_kind": asset.get("asset_kind"),
            "target_schema": target,
            "observed_fields": sorted(observed),
            "missing_fields": missing,
            "status": "mapped_with_missing_fields" if target and missing else "mapped" if target else "not_mapped",
            "note": "Missing fields are not fabricated; add only from an audited source.",
        })
    return {
        "schema_version": "mat-ai/material-schema-mapping-report/v1",
        "generated_at": _now(),
        "target_schemas": {
            name: list(fields)
            for name, fields in _SCHEMA_REQUIRED_FIELDS.items()
        },
        "asset_count": len(rows),
        "mapped_count": sum(row["status"] != "not_mapped" for row in rows),
        "rows": rows,
    }


def _build_license_audit(
    local_assets: Sequence[Mapping[str, Any]],
    external_registry: Mapping[str, Any],
) -> dict[str, Any]:
    local_counts = Counter(str(item.get("license_status") or "unknown") for item in local_assets)
    external_counts = Counter(
        str(item.get("license_status") or "unknown")
        for item in (external_registry.get("records") or [])
        if isinstance(item, Mapping)
    )
    return {
        "schema_version": "mat-ai/license-audit-report/v1",
        "generated_at": _now(),
        "local_license_status_counts": dict(sorted(local_counts.items())),
        "external_license_status_counts": dict(sorted(external_counts.items())),
        "review_required_count": local_counts.get("review_required", 0) + external_counts.get("review_required", 0),
        "unknown_count": local_counts.get("unknown", 0) + external_counts.get("unknown", 0),
        "local_assets": [
            {
                "dataset_id": item.get("dataset_id"),
                "local_path": item.get("local_path"),
                "source_hint": item.get("source_hint"),
                "license_status": item.get("license_status"),
                "redistribution": item.get("redistribution"),
            }
            for item in local_assets
        ],
        "external_sources": [
            {
                "dataset_id": item.get("dataset_id"),
                "source_url": item.get("source_url"),
                "license_status": item.get("license_status"),
                "access_controlled": item.get("access_controlled"),
                "ingestion_status": item.get("ingestion_status"),
            }
            for item in (external_registry.get("records") or [])
            if isinstance(item, Mapping)
        ],
        "redistribution_performed": False,
        "boundary": "A catalog status is an audit flag, not a license grant or permission to train.",
    }


def run_stage9_acceptance(
    project_root: str | Path,
    *,
    catalog_path: str | Path | None = None,
    write_registry: bool = True,
    registry_path: str | Path | None = None,
) -> dict[str, Any]:
    """Audit current assets and build the external source registry without downloads."""
    root = Path(project_root).resolve()
    catalog = (
        Path(catalog_path).expanduser().resolve()
        if catalog_path
        else root / "configs" / "data_governance" / "external_sources.v1.json"
    )
    errors: list[str] = []
    if not catalog.is_file():
        return {
            "schema_version": STAGE9_REPORT_SCHEMA,
            "generated_at": _now(),
            "status": "unavailable",
            "ok": False,
            "errors": [f"external_source_catalog_missing:{catalog}"],
            "requirements": [],
            "reports": {},
        }
    inventory_bundle = inventory_local_assets(root)
    inventory = inventory_bundle["inventory"]
    external_registry = register_external_sources(catalog, inventory)
    if not external_registry.get("ok"):
        errors.extend(str(item) for item in external_registry.get("errors") or [])
    local_assets = inventory.get("assets") or []
    quality = {
        "schema_version": "mat-ai/data-quality-report/v1",
        "generated_at": _now(),
        "asset_count": len(local_assets),
        "quality_status_counts": dict(sorted(Counter(
            str(item.get("quality_status") or "unknown") for item in local_assets
        ).items())),
        "assets": inventory_bundle["quality_rows"],
        "boundary": "Metadata and schema checks only; unit, physical condition and scientific-validity review remain required.",
    }
    duplicates = {
        "schema_version": "mat-ai/data-duplicate-report/v1",
        "generated_at": _now(),
        "assets_with_duplicate_identities": sum(
            bool(item.get("duplicate_identities")) for item in inventory_bundle["duplicate_rows"]
        ),
        "assets": inventory_bundle["duplicate_rows"],
        "limitations": [
            "Only bounded JSON/JSONL/CSV identity fields are scanned.",
            "Repeated material identifiers are not automatically scientific duplicates because conditions may differ.",
        ],
    }
    schema_mapping = _build_schema_mapping(local_assets)
    license_audit = _build_license_audit(local_assets, external_registry)

    verified_external = [
        item for item in external_registry.get("records") or []
        if isinstance(item, Mapping) and item.get("ingestion_status") == "audited" and item.get("license_verified")
    ]
    requirements = [
        {
            "id": "external_source_registry",
            "status": "contract_verified" if external_registry.get("ok") else "unavailable",
            "detail": f"{external_registry.get('record_count', 0)} sources catalogued; no automatic downloads",
        },
        {
            "id": "local_data_asset_inventory",
            "status": "verified" if local_assets else "requires_live_dataset",
            "detail": f"{len(local_assets)} local assets inventoried",
        },
        {
            "id": "license_audit",
            "status": "verified" if license_audit else "unavailable",
            "detail": f"{license_audit.get('review_required_count', 0)} records require license review",
        },
        {
            "id": "schema_mapping",
            "status": "contract_verified" if schema_mapping.get("asset_count") else "requires_live_dataset",
            "detail": f"{schema_mapping.get('mapped_count', 0)}/{schema_mapping.get('asset_count', 0)} assets mapped",
        },
        {
            "id": "external_data_ingestion",
            "status": "verified" if verified_external else "requires_live_dataset",
            "detail": f"{len(verified_external)} external sources have completed audited ingestion",
        },
    ]
    status = "unavailable" if errors else "requires_live_dataset" if not verified_external else "verified"
    return {
        "schema_version": STAGE9_REPORT_SCHEMA,
        "generated_at": _now(),
        "project_root": str(root),
        "status": status,
        "ok": not errors,
        "scope": "metadata_inventory_and_external_source_registry",
        "downloads_performed": False,
        "holdout_modified": False,
        "errors": errors,
        "requirements": requirements,
        "registry_path": str(Path(registry_path).expanduser().resolve()) if registry_path else None,
        "write_registry_requested": bool(write_registry),
        "reports": {
            "dataset_registry_report": external_registry,
            "license_audit": license_audit,
            "dataset_quality_report": quality,
            "duplicate_report": duplicates,
            "schema_mapping_report": schema_mapping,
            "local_asset_inventory": inventory,
        },
    }


def write_stage9_reports(
    report: Mapping[str, Any],
    output_dir: str | Path,
    *,
    registry_path: str | Path | None = None,
) -> dict[str, str]:
    destination = Path(output_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    written: dict[str, str] = {}
    combined = destination / "stage9_acceptance.json"
    write_json(combined, report)
    written["stage9_acceptance"] = str(combined)
    reports = report.get("reports") if isinstance(report.get("reports"), Mapping) else {}
    for name, filename in REPORT_FILENAMES.items():
        payload = reports.get(name)
        if isinstance(payload, Mapping):
            path = destination / filename
            write_json(path, payload)
            written[name] = str(path)
    if registry_path and isinstance(reports.get("dataset_registry_report"), Mapping):
        registry = Path(registry_path).expanduser().resolve()
        write_json(registry, reports["dataset_registry_report"])
        written["external_dataset_registry"] = str(registry)
    return written


__all__ = [
    "EXTERNAL_DATASET_REGISTRY_SCHEMA",
    "EXTERNAL_SOURCE_CATALOG_SCHEMA",
    "LOCAL_ASSET_INVENTORY_SCHEMA",
    "REPORT_FILENAMES",
    "STAGE9_REPORT_SCHEMA",
    "inventory_local_assets",
    "register_external_sources",
    "run_stage9_acceptance",
    "validate_source_catalog",
    "write_stage9_reports",
]
