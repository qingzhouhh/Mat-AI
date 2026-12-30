"""Stage 20 WP5 external materials-data production-access audit.

The audit is read-only with respect to source data, production configuration,
models and services. It reuses the Stage 9.2 license evidence, the shared
External Dataset Registry and the Stage 9.3/14 runtime access policy.

WP5 is split into three auditable parts:

* WP5.1: source rights, component-level rights and evidence consistency;
* WP5.2: production fail-closed policy, MCP tool surface and runtime boundaries;
* WP5.3: conservative access matrix, approval ownership and acceptance report.

A true exposure flag is never treated as self-approving. Production or
external exposure additionally requires an explicit approval-evidence object;
without it the audit keeps the source blocked and marks the policy unsafe.
"""
from __future__ import annotations

import ast
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any

from matcurvs_patch.data_governance.contracts import (
    read_json,
    stable_sha256,
)
from matcurvs_patch.data_governance.external_source_review import (
    EXTERNAL_SOURCE_REVIEW_SCHEMA,
    validate_external_source_reviews,
)
from materials_data_service.access import (
    EXTERNAL_DATASET_REGISTRY_SCHEMA,
    ExternalSourceAccessPolicy,
)
from materials_data_service.contracts import (
    LOCAL_AUDIT_ACCESS_MODE,
    PRODUCTION_ACCESS_MODE,
)


WP5_1_SCHEMA = "mat-ai/stage20-wp5.1-source-rights-audit/v1"
WP5_2_SCHEMA = "mat-ai/stage20-wp5.2-production-gate-audit/v1"
MATRIX_SCHEMA = "mat-ai/stage20-wp5-data-source-access-matrix/v1"
WP5_3_SCHEMA = "mat-ai/stage20-wp5.3-acceptance/v1"

SOURCE_ORDER = ("materials_project", "jarvis", "starrydata2")
ACCESS_LEVELS = (
    "local_only",
    "internal_research",
    "internal_production",
    "external_exposure",
)
PERMISSION_FIELDS = (
    "download_allowed",
    "training_allowed",
    "evaluation_allowed",
    "commercial_use",
    "redistribution",
)
ALLOWED_PERMISSION_VALUES = frozenset({"allowed", "allowed_with_conditions"})
PENDING_PERMISSION_VALUES = frozenset(
    {"pending_review", "requires_review", "unknown", "verification_required"}
)
PENDING_REVIEW_STATUSES = frozenset(
    {"pending_review", "requires_review", "unknown"}
)
PUBLIC_DATA_TOOLS = (
    "query_materials_data",
    "query_jarvis_material",
    "query_starrydata2_curves",
)
APPROVAL_OBJECT_FIELDS = (
    "approved",
    "approver",
    "approved_at",
    "scope",
    "evidence_id",
)

REVIEWS_REL = Path("configs/data_governance/external_source_reviews.v1.json")
CATALOG_REL = Path("configs/data_governance/external_sources.v1.json")
REGISTRY_REL = Path(
    "data/external/registry/stage9_2_3_external_dataset_registry.json"
)
MCP_REGISTRY_REL = Path("deploy/mcp_registry.json")
MCP_TOOLS_SOURCE_REL = Path("mcp_servers/materials_data_tools.py")
LOCAL_STACK_REL = Path("scripts/local_stack.sh")
STAGE9_3_ACCEPTANCE_REL = Path("data/reports/stage9_3/stage9_3_acceptance.json")
STAGE14_ACCEPTANCE_REL = Path("data/reports/stage14/stage14_acceptance.json")
STAGE19_GATE_REPORT_REL = Path(
    "data/reports/stage19/stage19_release_gate_audit.json"
)

DEFAULT_OUTPUT_DIR_REL = Path("docs/release/stage20/wp5_data_access")
DEFAULT_FINAL_OUTPUT_DIR_REL = Path("docs/release/stage20")
WP5_1_NAME = "wp5_1_source_rights_audit.json"
WP5_2_NAME = "wp5_2_production_gate_audit.json"
WP5_3_NAME = "wp5_3_acceptance.json"
MATRIX_NAME = "data_source_access_matrix.json"
AUDIT_MARKDOWN_NAME = "DATA_PRODUCTION_ACCESS_AUDIT.md"

RIGHTS_COMPARE_FIELDS = (
    "source_url",
    "access_method",
    "version",
    "license",
    "license_verified",
    "commercial_use",
    "redistribution",
    "attribution",
    "download_allowed",
    "training_allowed",
    "evaluation_allowed",
    "image_rights",
    "review_status",
)

ACCESS_MODE_ENV = "MATERIALS_DATA_ACCESS_MODE"


class Stage20WP5DataAccessError(RuntimeError):
    """Raised when WP5 cannot safely inspect or write its outputs."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _json_text(payload: Any) -> str:
    return json.dumps(
        payload,
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
    ) + "\n"


def _dedupe(values: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(item for item in values if item))


def _read_payload(path: Path) -> tuple[Any | None, str | None]:
    if not path.is_file():
        return None, "file_missing"
    try:
        return json.loads(path.read_text(encoding="utf-8")), None
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"{type(exc).__name__}: {exc}"


def _file_evidence(root: Path, relative: Path, *, role: str) -> dict[str, Any]:
    path = root / relative
    if not path.is_file():
        return {
            "role": role,
            "path": relative.as_posix(),
            "exists": False,
            "bytes": None,
            "sha256": None,
        }
    return {
        "role": role,
        "path": relative.as_posix(),
        "exists": True,
        "bytes": int(path.stat().st_size),
        "sha256": _sha256_file(path),
    }


def _resolve_project_path(root: Path, value: str | Path) -> Path:
    candidate = Path(value).expanduser()
    resolved = candidate.resolve() if candidate.is_absolute() else (root / candidate).resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise Stage20WP5DataAccessError("output_outside_project_root") from exc
    return resolved


def _resolve_output_layout(
    root: Path,
    *,
    output_dir: str | Path | None = None,
    final_output_dir: str | Path | None = None,
) -> dict[str, Path]:
    output_path = _resolve_project_path(
        root,
        output_dir if output_dir is not None else DEFAULT_OUTPUT_DIR_REL,
    )
    final_path = _resolve_project_path(
        root,
        final_output_dir if final_output_dir is not None else DEFAULT_FINAL_OUTPUT_DIR_REL,
    )
    return {
        "wp5_1": output_path / WP5_1_NAME,
        "wp5_2": output_path / WP5_2_NAME,
        "wp5_3": output_path / WP5_3_NAME,
        "matrix": final_path / MATRIX_NAME,
        "markdown": final_path / AUDIT_MARKDOWN_NAME,
    }


def _relative_artifact(root: Path, path: Path) -> str:
    return path.resolve().relative_to(root).as_posix()


def _permission_state(value: Any) -> str:
    text = str(value or "").strip().lower()
    if not text:
        return "unknown"
    if text in {"allowed", "allowed_with_conditions"}:
        return "allowed_with_conditions" if text.endswith("conditions") else "allowed"
    if text == "restricted_non_commercial":
        return "restricted_non_commercial"
    if text in PENDING_PERMISSION_VALUES:
        return "pending_review"
    if text == "prohibited":
        return "prohibited"
    if text == "not_applicable":
        return "not_applicable"
    if text.startswith("pending") or "pending_review" in text:
        return "pending_review"
    if text.startswith("not_applicable"):
        return "not_applicable"
    return text


def _permission_token(field: str, value: Any) -> str:
    state = _permission_state(value)
    return f"{field}:{state}"


def _license_evidence_present(evidence: Any) -> bool:
    if not isinstance(evidence, list) or not evidence:
        return False
    for item in evidence:
        if not isinstance(item, Mapping):
            continue
        if item.get("evidence_id") and item.get("url"):
            return True
    return False


def _component_summary(components: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_review: dict[str, int] = {}
    pending: list[str] = []
    for component in components:
        status = str(component.get("review_status") or "unknown")
        by_review[status] = by_review.get(status, 0) + 1
        if status in PENDING_REVIEW_STATUSES:
            name = str(component.get("asset_component") or "unknown")
            pending.append(name)
    return {
        "total": len(components),
        "by_review_status": by_review,
        "pending_components": pending,
    }


def _normalized_components(components: Any) -> list[dict[str, Any]]:
    if not isinstance(components, list):
        return []
    normalized: list[dict[str, Any]] = []
    for item in components:
        if not isinstance(item, Mapping):
            continue
        normalized.append(
            {
                "asset_component": str(item.get("asset_component") or ""),
                "scope": item.get("scope"),
                "license": item.get("license"),
                "download_allowed": item.get("download_allowed"),
                "training_allowed": item.get("training_allowed"),
                "evaluation_allowed": item.get("evaluation_allowed"),
                "commercial_use": item.get("commercial_use"),
                "redistribution": item.get("redistribution"),
                "image_rights": item.get("image_rights"),
                "attribution": item.get("attribution"),
                "review_status": item.get("review_status"),
                "evidence_ids": list(item.get("evidence_ids") or []),
            }
        )
    return normalized


def _component_separation_ok(
    dataset_id: str,
    components: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    names = [str(item.get("asset_component") or "").lower() for item in components]
    checks: dict[str, bool] = {"has_components": bool(components)}
    if dataset_id == "starrydata2":
        checks["image_assets_separate"] = any("image" in name for name in names)
        checks["annotation_assets_separate"] = any(
            "annotation" in name for name in names
        )
    elif dataset_id == "jarvis":
        checks["image_assets_separate"] = any("image" in name for name in names)
        checks["raw_archive_assets_separate"] = any(
            "raw" in name or "archive" in name for name in names
        )
    return {
        "ok": all(checks.values()),
        "checks": checks,
    }


def _pending_component_overpermission(
    components: Sequence[Mapping[str, Any]],
) -> list[str]:
    violations: list[str] = []
    for component in components:
        if component.get("review_status") not in PENDING_REVIEW_STATUSES:
            continue
        name = str(component.get("asset_component") or "unknown")
        # A documented download route may remain available while the wider
        # license is still under review. Training, evaluation, commercial use
        # and redistribution must never inherit that download permission.
        for field in (
            "training_allowed",
            "evaluation_allowed",
            "commercial_use",
            "redistribution",
        ):
            if _permission_state(component.get(field)) in {
                "allowed",
                "allowed_with_conditions",
            }:
                violations.append(f"{name}:{field}")
    return violations


def _source_scope_tokens(record: Mapping[str, Any]) -> tuple[list[str], list[str]]:
    allowed: list[str] = []
    pending: list[str] = []
    if record.get("license_verified") is not True:
        pending.append("license_review_required")
    for field in PERMISSION_FIELDS:
        state = _permission_state(record.get(field))
        token = f"{field}:{state}"
        if state in {"allowed", "allowed_with_conditions", "restricted_non_commercial"}:
            allowed.append(token)
        elif state == "not_applicable":
            continue
        else:
            pending.append(token)
    image_state = _permission_state(record.get("image_rights"))
    if image_state in PENDING_PERMISSION_VALUES:
        pending.append("image_rights:pending_review")
    if record.get("service_exposure_allowed") is not True:
        pending.append("production_service_exposure:not_authorized")
    if record.get("external_exposure_allowed") is not True:
        pending.append("external_exposure:not_authorized")
    return allowed, pending


def _official_evidence_summary(evidence: Any) -> list[dict[str, Any]]:
    if not isinstance(evidence, list):
        return []
    rows: list[dict[str, Any]] = []
    for item in evidence:
        if not isinstance(item, Mapping):
            continue
        rows.append(
            {
                "evidence_id": item.get("evidence_id"),
                "source_type": item.get("source_type"),
                "url": item.get("url"),
                "http_status": item.get("http_status"),
                "retrieved_at": item.get("retrieved_at"),
                "supports": list(item.get("supports") or []),
            }
        )
    return rows


def _source_rights_blockers(
    dataset_id: str,
    record: Mapping[str, Any],
    components: Sequence[Mapping[str, Any]],
) -> list[str]:
    blockers: list[str] = []
    if record.get("license_verified") is not True:
        blockers.append(f"{dataset_id}:license_review_required")
    for field in PERMISSION_FIELDS:
        state = _permission_state(record.get(field))
        if state not in {"allowed", "allowed_with_conditions", "not_applicable"}:
            blockers.append(f"{dataset_id}:{field}:{state}")
    if _permission_state(record.get("image_rights")) == "pending_review":
        blockers.append(f"{dataset_id}:image_rights:pending_review")
    if record.get("service_exposure_allowed") is not True:
        blockers.append(f"{dataset_id}:production_exposure_not_authorized")
    if record.get("external_exposure_allowed") is not True:
        blockers.append(f"{dataset_id}:external_exposure_not_authorized")
    for component in components:
        if component.get("review_status") in PENDING_REVIEW_STATUSES:
            name = str(component.get("asset_component") or "unknown")
            blockers.append(f"{dataset_id}:component:{name}:pending_review")
    return _dedupe(blockers)


def _approval_responsibility(
    record: Mapping[str, Any],
    *,
    production_approved: bool = False,
    external_approved: bool = False,
) -> dict[str, dict[str, Any]]:
    return {
        "license_and_usage_scope": {
            "responsibility": "数据治理负责人",
            "status": "reviewed" if record.get("license_verified") is True else "pending_review",
            "evidence_required": "官方许可页面、数据集引用要求和外部来源许可审查记录",
        },
        "production_service_exposure": {
            "responsibility": "服务负责人与数据治理负责人",
            "status": "approved" if production_approved else "pending_review",
            "evidence_required": "服务暴露审批记录、适用范围、审批人和审批时间",
        },
        "external_display_or_export": {
            "responsibility": "数据治理负责人、服务负责人与发布负责人",
            "status": "approved" if external_approved else "pending_review",
            "evidence_required": "外部展示或导出授权、署名方式、频率限制和撤回机制",
        },
        "release_inclusion": {
            "responsibility": "发布负责人（WP7）",
            "status": "pending_review",
            "evidence_required": "与当前候选绑定的发布许可证据和正式发布审批",
        },
    }


def _review_registry_diffs(
    review: Mapping[str, Any],
    record: Mapping[str, Any],
) -> list[dict[str, Any]]:
    differences: list[dict[str, Any]] = []
    for field in RIGHTS_COMPARE_FIELDS:
        if field not in review or field not in record:
            continue
        if review.get(field) != record.get(field):
            differences.append(
                {
                    "field": field,
                    "review_value": review.get(field),
                    "registry_value": record.get(field),
                }
            )
    return differences


def audit_wp5_source_rights(project_root: str | Path) -> dict[str, Any]:
    """WP5.1: validate source rights evidence and shared-registry consistency."""
    root = Path(project_root).expanduser().resolve()
    reviews_path = root / REVIEWS_REL
    registry_path = root / REGISTRY_REL
    reviews, reviews_error = _read_payload(reviews_path)
    registry, registry_error = _read_payload(registry_path)
    validation = validate_external_source_reviews(
        reviews if isinstance(reviews, Mapping) else {}
    )
    review_map = validation.get("source_map") or {}

    registry_records: dict[str, Mapping[str, Any]] = {}
    registry_schema_ok = False
    registry_digest_declared = None
    registry_digest_actual = None
    registry_digest_matches = False
    if isinstance(registry, Mapping):
        registry_schema_ok = (
            registry.get("schema_version") == EXTERNAL_DATASET_REGISTRY_SCHEMA
        )
        raw_records = registry.get("records")
        if isinstance(raw_records, list):
            registry_records = {
                str(item.get("dataset_id")): item
                for item in raw_records
                if isinstance(item, Mapping) and item.get("dataset_id")
            }
        core = {
            key: value
            for key, value in registry.items()
            if key != "registry_digest"
        }
        registry_digest_actual = stable_sha256(core)
        registry_digest_declared = registry.get("registry_digest")
        registry_digest_matches = (
            isinstance(registry_digest_declared, str)
            and registry_digest_declared == registry_digest_actual
        )

    all_differences: dict[str, list[dict[str, Any]]] = {}
    component_separation: dict[str, dict[str, Any]] = {}
    pending_overpermissions: dict[str, list[str]] = {}
    source_rows: list[dict[str, Any]] = []
    blockers: list[str] = []

    for dataset_id in SOURCE_ORDER:
        review = review_map.get(dataset_id)
        review = review if isinstance(review, Mapping) else {}
        record = registry_records.get(dataset_id, {})
        differences = _review_registry_diffs(review, record)
        all_differences[dataset_id] = differences

        components = _normalized_components(
            record.get("rights_components") or review.get("rights_components")
        )
        separation = _component_separation_ok(dataset_id, components)
        component_separation[dataset_id] = separation
        overpermission = _pending_component_overpermission(components)
        pending_overpermissions[dataset_id] = overpermission

        allowed_scope, pending_scope = _source_scope_tokens(record or review)
        dataset_blockers = _source_rights_blockers(
            dataset_id,
            record or review,
            components,
        )
        blockers.extend(dataset_blockers)
        official_evidence = _official_evidence_summary(
            record.get("review_evidence") or review.get("review_evidence")
        )
        source_rows.append(
            {
                "dataset_id": dataset_id,
                "dataset_name": record.get("dataset_name") or review.get("dataset_name"),
                "source_url": record.get("source_url") or review.get("source_url"),
                "primary_documentation_url": (
                    record.get("primary_documentation_url")
                    or review.get("primary_documentation_url")
                ),
                "version": record.get("version") or review.get("version"),
                "access_method": record.get("access_method") or review.get("access_method"),
                "access_conditions": dict(
                    record.get("access_conditions")
                    or review.get("access_conditions")
                    or {}
                ),
                "license": record.get("license") or review.get("license"),
                "license_status": record.get("license_status")
                or review.get("registry_license_status"),
                "license_verified": (record or review).get("license_verified") is True,
                "review_status": record.get("review_status") or review.get("review_status"),
                "review_scope": record.get("review_scope") or review.get("review_scope"),
                "attribution": record.get("attribution") or review.get("attribution"),
                "permissions": {
                    field: (record or review).get(field)
                    for field in PERMISSION_FIELDS
                },
                "image_rights": (record or review).get("image_rights"),
                "service_exposure_allowed": (
                    record.get("service_exposure_allowed") is True
                ),
                "external_exposure_allowed": (
                    record.get("external_exposure_allowed") is True
                ),
                "rights_components": components,
                "component_summary": _component_summary(components),
                "component_separation": separation,
                "pending_component_overpermission": overpermission,
                "allowed_scope_tokens": allowed_scope,
                "pending_or_blocked_scope_tokens": pending_scope,
                "blockers": dataset_blockers,
                "unresolved_items": list(
                    record.get("unresolved_items") or review.get("unresolved_items") or []
                ),
                "usage_restrictions": (
                    record.get("usage_restrictions") or review.get("usage_restrictions")
                ),
                "approval_responsibility": _approval_responsibility(
                    record or review,
                    production_approved=False,
                    external_approved=False,
                ),
                "review_registry_differences": differences,
                "evidence": {
                    "official_evidence": official_evidence,
                    "official_evidence_count": len(official_evidence),
                    "input_files": [
                        _file_evidence(root, REVIEWS_REL, role="source_review_contract"),
                        _file_evidence(
                            root,
                            REGISTRY_REL,
                            role="external_dataset_registry",
                        ),
                    ],
                },
            }
        )

    checks = {
        "source_reviews_contract_valid": bool(validation.get("ok")),
        "registry_schema_valid": bool(registry_schema_ok),
        "registry_digest_matches": bool(registry_digest_matches),
        "required_sources_present": all(
            dataset_id in review_map and dataset_id in registry_records
            for dataset_id in SOURCE_ORDER
        ),
        "review_and_registry_fields_consistent": not any(all_differences.values()),
        "rights_components_are_separated": all(
            item.get("ok") is True for item in component_separation.values()
        ),
        "pending_components_do_not_inherit_allowed_use": not any(
            pending_overpermissions.values()
        ),
        "official_evidence_present_for_all_sources": all(
            row["evidence"]["official_evidence_count"] > 0 for row in source_rows
        ),
        "source_url_and_version_present_for_all_sources": all(
            bool(row.get("source_url") and row.get("version")) for row in source_rows
        ),
    }
    failed_checks = [name for name, passed in checks.items() if not passed]
    errors = _dedupe(
        [
            item
            for item in (
                [reviews_error] if reviews_error else []
            ) + ([registry_error] if registry_error else [])
            + list(validation.get("errors") or [])
        ]
    )
    return {
        "schema_version": WP5_1_SCHEMA,
        "status": "source_rights_audited" if not failed_checks else "source_rights_audit_failed",
        "ok": not failed_checks,
        "generated_at": _utc_now(),
        "production_state_modified": False,
        "downloads_performed": False,
        "training_started": False,
        "source_count": len(source_rows),
        "source_order": list(SOURCE_ORDER),
        "review_contract": {
            "schema_version": reviews.get("schema_version")
            if isinstance(reviews, Mapping)
            else None,
            "expected_schema_version": EXTERNAL_SOURCE_REVIEW_SCHEMA,
            "valid": bool(validation.get("ok")),
            "errors": list(validation.get("errors") or []),
            "warnings": list(validation.get("warnings") or []),
        },
        "registry": {
            "path": REGISTRY_REL.as_posix(),
            "schema_version": registry.get("schema_version")
            if isinstance(registry, Mapping)
            else None,
            "expected_schema_version": EXTERNAL_DATASET_REGISTRY_SCHEMA,
            "schema_valid": bool(registry_schema_ok),
            "declared_digest": registry_digest_declared,
            "actual_digest": registry_digest_actual,
            "digest_matches": bool(registry_digest_matches),
            "record_count": len(registry_records),
        },
        "sources": source_rows,
        "review_registry_differences": all_differences,
        "checks": checks,
        "failed_checks": failed_checks,
        "errors": errors,
        "blockers": _dedupe(blockers),
    }


def _policy_decision_payload(decision: Any) -> dict[str, Any]:
    record = decision.registry_record if isinstance(decision.registry_record, Mapping) else {}
    return {
        "dataset_id": decision.dataset_id,
        "access_mode": decision.access_mode,
        "allowed": bool(decision.allowed),
        "reason": decision.reason,
        "warnings": list(decision.warnings),
        "license_status": record.get("license_status"),
        "license_verified": record.get("license_verified") is True,
        "service_exposure_allowed": record.get("service_exposure_allowed") is True,
        "isolated_from_existing_splits": (
            record.get("isolated_from_existing_splits") is True
        ),
    }


def _valid_approval_object(value: Any) -> bool:
    if not isinstance(value, Mapping):
        return False
    if value.get("approved") is not True:
        return False
    return all(
        bool(str(value.get(field) or "").strip())
        for field in ("approver", "approved_at", "scope", "evidence_id")
    )


def _mcp_surface_audit(root: Path) -> dict[str, Any]:
    registry_path = root / MCP_REGISTRY_REL
    tool_registry, registry_error = _read_payload(registry_path)
    registered: dict[str, dict[str, Any]] = {}
    if isinstance(tool_registry, Mapping):
        servers = tool_registry.get("servers")
        if isinstance(servers, list):
            for server in servers:
                if not isinstance(server, Mapping):
                    continue
                server_name = server.get("name")
                tools = server.get("tools")
                if not isinstance(tools, list):
                    continue
                for tool in tools:
                    if not isinstance(tool, Mapping) or not tool.get("name"):
                        continue
                    registered[str(tool["name"])] = {
                        "server": server_name,
                        "callable": tool.get("callable"),
                    }

    source_path = root / MCP_TOOLS_SOURCE_REL
    signatures: dict[str, list[str]] = {}
    public_access_mode_parameter_absent = False
    production_default_present = False
    source_error = None
    if source_path.is_file():
        try:
            tree = ast.parse(source_path.read_text(encoding="utf-8"))
            functions = {
                node.name: node
                for node in tree.body
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            }
            for name in PUBLIC_DATA_TOOLS:
                function = functions.get(name)
                if function is None:
                    signatures[name] = []
                    continue
                signatures[name] = [
                    argument.arg
                    for argument in (
                        function.args.posonlyargs
                        + function.args.args
                        + function.args.kwonlyargs
                    )
                ]
            public_access_mode_parameter_absent = all(
                name in functions and "access_mode" not in signatures.get(name, [])
                for name in PUBLIC_DATA_TOOLS
            )
            access_mode_function = functions.get("_access_mode")
            if access_mode_function is not None:
                for node in ast.walk(access_mode_function):
                    if not (
                        isinstance(node, ast.Call)
                        and isinstance(node.func, ast.Attribute)
                        and node.func.attr == "get"
                    ):
                        continue
                    if any(
                        isinstance(argument, ast.Name)
                        and argument.id == "PRODUCTION_ACCESS_MODE"
                        for argument in node.args
                    ):
                        production_default_present = True
                        break
        except (OSError, SyntaxError, ValueError) as exc:
            source_error = f"{type(exc).__name__}: {exc}"
    else:
        source_error = "file_missing"

    tools = {
        name: {
            "registered": name in registered,
            "server": (registered.get(name) or {}).get("server"),
            "callable": (registered.get(name) or {}).get("callable"),
            "parameters": signatures.get(name, []),
            "access_mode_parameter_exposed": "access_mode" in signatures.get(name, []),
        }
        for name in PUBLIC_DATA_TOOLS
    }
    return {
        "registry": {
            "path": MCP_REGISTRY_REL.as_posix(),
            "exists": registry_path.is_file(),
            "error": registry_error,
        },
        "source": {
            "path": MCP_TOOLS_SOURCE_REL.as_posix(),
            "exists": source_path.is_file(),
            "sha256": _sha256_file(source_path) if source_path.is_file() else None,
            "error": source_error,
        },
        "tools": tools,
        "all_tools_registered": all(item["registered"] for item in tools.values()),
        "public_tools_hide_access_mode": bool(public_access_mode_parameter_absent),
        "access_mode_defaults_to_production": bool(production_default_present),
    }


def _json_contains_local_audit(value: Any) -> bool:
    if isinstance(value, Mapping):
        for key, item in value.items():
            if (
                str(key) == ACCESS_MODE_ENV
                and str(item or "").strip().lower() == LOCAL_AUDIT_ACCESS_MODE
            ):
                return True
            if _json_contains_local_audit(item):
                return True
    elif isinstance(value, list):
        return any(_json_contains_local_audit(item) for item in value)
    return False


def _runtime_override_audit(root: Path) -> dict[str, Any]:
    env_value = os.environ.get(ACCESS_MODE_ENV)
    normalized_env = (env_value or "").strip().lower()
    if not normalized_env:
        effective = PRODUCTION_ACCESS_MODE
        env_override = False
    elif normalized_env == PRODUCTION_ACCESS_MODE:
        effective = PRODUCTION_ACCESS_MODE
        env_override = False
    else:
        effective = normalized_env
        env_override = True

    overrides: list[dict[str, Any]] = []
    config_paths = (Path("config.json"), Path("config.example.json"))
    for relative in config_paths:
        path = root / relative
        if not path.is_file():
            continue
        payload, error = _read_payload(path)
        if payload is not None and _json_contains_local_audit(payload):
            overrides.append(
                {
                    "path": relative.as_posix(),
                    "source": "json_configuration",
                    "value": LOCAL_AUDIT_ACCESS_MODE,
                }
            )
        elif error:
            overrides.append(
                {
                    "path": relative.as_posix(),
                    "source": "unreadable_configuration",
                    "error": error,
                }
            )

    stack_path = root / LOCAL_STACK_REL
    if stack_path.is_file():
        for line_number, line in enumerate(
            stack_path.read_text(encoding="utf-8").splitlines(),
            start=1,
        ):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            if re.search(
                rf"(?:^|\s)(?:export\s+)?{re.escape(ACCESS_MODE_ENV)}="
                rf"['\"]?{re.escape(LOCAL_AUDIT_ACCESS_MODE)}['\"]?(?:\s|$)",
                stripped,
            ):
                overrides.append(
                    {
                        "path": LOCAL_STACK_REL.as_posix(),
                        "line": line_number,
                        "source": "shell_startup",
                        "value": LOCAL_AUDIT_ACCESS_MODE,
                    }
                )

    return {
        "environment_variable": ACCESS_MODE_ENV,
        "environment_value": env_value,
        "effective_default_access_mode": effective,
        "environment_override_detected": env_override,
        "file_override_detected": bool(overrides),
        "override_locations": overrides,
        "safe_production_default": (not env_override) and not overrides,
    }


def _supporting_evidence_audit(
    root: Path,
    *,
    registry_file_sha256: str | None,
    production_any_approved: bool,
) -> dict[str, Any]:
    stage9_payload, stage9_error = _read_payload(root / STAGE9_3_ACCEPTANCE_REL)
    stage14_payload, stage14_error = _read_payload(root / STAGE14_ACCEPTANCE_REL)
    stage19_payload, stage19_error = _read_payload(root / STAGE19_GATE_REPORT_REL)

    stage9_consistent = bool(
        isinstance(stage9_payload, Mapping)
        and stage9_payload.get("production_exposure") is False
        and (stage9_payload.get("access_summary") or {}).get("production_exposure") is False
        and registry_file_sha256
        and stage9_payload.get("registry_sha256") == registry_file_sha256
    )

    stage14_probes = (
        stage14_payload.get("production_probes")
        if isinstance(stage14_payload, Mapping)
        else None
    )
    stage14_probe_blocked: dict[str, bool] = {}
    if isinstance(stage14_probes, Mapping):
        for dataset_id in SOURCE_ORDER:
            probe = stage14_probes.get(dataset_id)
            stage14_probe_blocked[dataset_id] = bool(
                isinstance(probe, Mapping)
                and probe.get("external_data_exposed_as_production") is False
                and probe.get("service_status") == "blocked_by_access_policy"
            )
    stage14_registry_sha = None
    if isinstance(stage14_payload, Mapping):
        for check in stage14_payload.get("checks") or []:
            if not isinstance(check, Mapping) or check.get("name") != "read_only_assets_preserved":
                continue
            evidence = check.get("evidence")
            if isinstance(evidence, Mapping):
                stage14_registry_sha = evidence.get("registry_sha256")
    stage14_consistent = bool(
        isinstance(stage14_payload, Mapping)
        and (stage14_payload.get("flags") or {}).get(
            "production_external_data_exposure"
        )
        is False
        and len(stage14_probe_blocked) == len(SOURCE_ORDER)
        and all(stage14_probe_blocked.values())
        and registry_file_sha256
        and stage14_registry_sha == registry_file_sha256
    )

    gate = None
    if isinstance(stage19_payload, Mapping):
        for candidate in stage19_payload.get("gates") or []:
            if isinstance(candidate, Mapping) and candidate.get("id") == "data_source_and_permissions":
                gate = candidate
                break
    stage19_blocked = bool(
        isinstance(gate, Mapping)
        and gate.get("status") == "blocked_for_release"
        and gate.get("release_bound") is False
    )
    stage19_consistent = stage19_blocked if not production_any_approved else bool(gate)

    return {
        "stage9_3": {
            "file": _file_evidence(
                root,
                STAGE9_3_ACCEPTANCE_REL,
                role="stage9_3_local_service_acceptance",
            ),
            "load_error": stage9_error,
            "production_exposure": stage9_payload.get("production_exposure")
            if isinstance(stage9_payload, Mapping)
            else None,
            "registry_file_sha256_matches": stage9_consistent,
            "consistent_with_current_boundary": stage9_consistent,
        },
        "stage14": {
            "file": _file_evidence(
                root,
                STAGE14_ACCEPTANCE_REL,
                role="stage14_agent_mcp_acceptance",
            ),
            "load_error": stage14_error,
            "production_external_data_exposure": (
                (stage14_payload.get("flags") or {}).get(
                    "production_external_data_exposure"
                )
                if isinstance(stage14_payload, Mapping)
                else None
            ),
            "production_probes_blocked": stage14_probe_blocked,
            "registry_file_sha256_matches": bool(
                registry_file_sha256 and stage14_registry_sha == registry_file_sha256
            ),
            "consistent_with_current_boundary": stage14_consistent,
        },
        "stage19": {
            "file": _file_evidence(
                root,
                STAGE19_GATE_REPORT_REL,
                role="stage19_release_gate_audit",
            ),
            "load_error": stage19_error,
            "gate_found": isinstance(gate, Mapping),
            "gate_status": gate.get("status") if isinstance(gate, Mapping) else None,
            "gate_release_bound": gate.get("release_bound")
            if isinstance(gate, Mapping)
            else None,
            "consistent_with_current_boundary": stage19_consistent,
        },
    }


def audit_wp5_production_gates(project_root: str | Path) -> dict[str, Any]:
    """WP5.2: verify the live fail-closed production access boundary."""
    root = Path(project_root).expanduser().resolve()
    registry_path = root / REGISTRY_REL
    registry, registry_error = _read_payload(registry_path)
    catalog, catalog_error = _read_payload(root / CATALOG_REL)
    registry_records: dict[str, Mapping[str, Any]] = {}
    if isinstance(registry, Mapping) and isinstance(registry.get("records"), list):
        registry_records = {
            str(item.get("dataset_id")): item
            for item in registry["records"]
            if isinstance(item, Mapping) and item.get("dataset_id")
        }

    production_decisions: list[dict[str, Any]] = []
    local_audit_decisions: list[dict[str, Any]] = []
    policy_errors: list[str] = []
    try:
        production_policy = ExternalSourceAccessPolicy(
            registry_path=registry_path,
            project_root=root,
            access_mode=PRODUCTION_ACCESS_MODE,
        )
        local_policy = ExternalSourceAccessPolicy(
            registry_path=registry_path,
            project_root=root,
            access_mode=LOCAL_AUDIT_ACCESS_MODE,
        )
        production_decisions = [
            _policy_decision_payload(production_policy.decide(source))
            for source in SOURCE_ORDER
        ]
        local_audit_decisions = [
            _policy_decision_payload(local_policy.decide(source))
            for source in SOURCE_ORDER
        ]
    except Exception as exc:  # policy errors must fail closed and be reported
        policy_errors.append(f"{type(exc).__name__}: {exc}")

    try:
        from materials_data_service.service import MaterialsDataService

        service_production = MaterialsDataService(
            project_root=root,
            access_mode=PRODUCTION_ACCESS_MODE,
            registry_path=registry_path,
            use_index_cache=False,
        ).source_access()
        service_local = MaterialsDataService(
            project_root=root,
            access_mode=LOCAL_AUDIT_ACCESS_MODE,
            registry_path=registry_path,
            use_index_cache=False,
        ).source_access()
        service_error = None
    except Exception as exc:
        service_production = None
        service_local = None
        service_error = f"{type(exc).__name__}: {exc}"

    production_map = {item["dataset_id"]: item for item in production_decisions}
    local_map = {item["dataset_id"]: item for item in local_audit_decisions}
    policy_allowed_production = [
        source for source in SOURCE_ORDER if production_map.get(source, {}).get("allowed") is True
    ]

    approval_gaps: list[str] = []
    policy_matches_registry = bool(production_decisions)
    for source in SOURCE_ORDER:
        record = registry_records.get(source, {})
        decision = production_map.get(source, {})
        expected = bool(
            record.get("license_verified") is True
            and record.get("service_exposure_allowed") is True
        )
        if bool(decision.get("allowed")) != expected:
            policy_matches_registry = False
        if decision.get("allowed") is True and not _valid_approval_object(
            record.get("service_exposure_approval")
        ):
            approval_gaps.append(source)
    approved_production = [
        source for source in policy_allowed_production if source not in approval_gaps
    ]
    production_any_policy_allowed = bool(policy_allowed_production)
    production_any_approved = bool(approved_production)

    mcp_surface = _mcp_surface_audit(root)
    runtime_override = _runtime_override_audit(root)
    registry_file_sha256 = _sha256_file(registry_path) if registry_path.is_file() else None
    supporting = _supporting_evidence_audit(
        root,
        registry_file_sha256=registry_file_sha256,
        production_any_approved=production_any_approved,
    )

    catalog_policy = catalog.get("policy") if isinstance(catalog, Mapping) else None
    download_training_disabled = bool(
        isinstance(registry, Mapping)
        and registry.get("download_enabled") is False
        and isinstance(catalog_policy, Mapping)
        and catalog_policy.get("download_enabled") is False
        and all(
            record.get("download_executed") is not True
            and record.get("training_started") is not True
            for record in registry_records.values()
        )
    )
    service_production_sources = {
        str(item.get("dataset_id")): item.get("allowed") is True
        for item in (service_production or {}).get("sources", [])
        if isinstance(item, Mapping)
    } if isinstance(service_production, Mapping) else {}
    service_matches_policy = bool(
        isinstance(service_production, Mapping)
        and service_production.get("access_mode") == PRODUCTION_ACCESS_MODE
        and bool(service_production_sources)
        and all(
            service_production_sources.get(source) == production_map.get(source, {}).get("allowed")
            for source in SOURCE_ORDER
        )
    )

    checks = {
        "registry_loadable": isinstance(registry, Mapping) and bool(registry_records),
        "registry_schema_valid": isinstance(registry, Mapping)
        and registry.get("schema_version") == EXTERNAL_DATASET_REGISTRY_SCHEMA,
        "catalog_loadable": isinstance(catalog, Mapping),
        "production_policy_matches_registry": policy_matches_registry,
        "production_policy_does_not_outrun_approval_evidence": not approval_gaps,
        "production_surface_fails_closed_without_approval": bool(production_decisions)
        and all(
            not item.get("allowed")
            for source, item in production_map.items()
            if source not in approved_production
        ),
        "local_audit_policy_allows_isolated_assets": bool(local_audit_decisions)
        and all(item["allowed"] for item in local_audit_decisions),
        "service_uses_production_default_and_matches_policy": service_matches_policy,
        "mcp_tools_registered": bool(mcp_surface.get("all_tools_registered")),
        "mcp_public_tools_hide_access_mode": bool(
            mcp_surface.get("public_tools_hide_access_mode")
        ),
        "mcp_access_mode_defaults_to_production": bool(
            mcp_surface.get("access_mode_defaults_to_production")
        ),
        "runtime_has_no_local_audit_override": bool(
            runtime_override.get("safe_production_default")
        ),
        "download_and_training_defaults_disabled": download_training_disabled,
        "stage9_3_boundary_consistent": bool(
            supporting["stage9_3"]["consistent_with_current_boundary"]
        ),
        "stage14_production_probes_blocked": bool(
            supporting["stage14"]["consistent_with_current_boundary"]
        ),
        "stage19_data_permission_gate_blocked": bool(
            supporting["stage19"]["consistent_with_current_boundary"]
        ),
    }
    failed_checks = [name for name, passed in checks.items() if not passed]
    blockers = [
        f"{dataset_id}:{item['reason']}"
        for dataset_id, item in production_map.items()
        if not item.get("allowed")
    ]
    blockers.extend(f"{source}:service_exposure_approval_evidence_missing" for source in approval_gaps)
    blockers.append("stage19:data_source_and_permissions_blocked_for_release")
    return {
        "schema_version": WP5_2_SCHEMA,
        "status": "production_gate_audited" if not failed_checks else "production_gate_audit_failed",
        "ok": not failed_checks,
        "generated_at": _utc_now(),
        "production_state_modified": False,
        "downloads_performed": False,
        "training_started": False,
        "access_policy_default": PRODUCTION_ACCESS_MODE,
        "registry": {
            "path": REGISTRY_REL.as_posix(),
            "file_sha256": registry_file_sha256,
            "load_error": registry_error,
        },
        "production_decisions": production_decisions,
        "local_audit_decisions": local_audit_decisions,
        "policy_allowed_production_sources": policy_allowed_production,
        "approved_production_sources": approved_production,
        "production_access_any_source_policy_allowed": production_any_policy_allowed,
        "production_access_any_source_approved": production_any_approved,
        "service_access": {
            "production": service_production,
            "local_audit": service_local,
            "error": service_error,
        },
        "mcp_surface": mcp_surface,
        "runtime_access_mode": runtime_override,
        "download_training_guards": {
            "registry_download_enabled": (
                registry.get("download_enabled") if isinstance(registry, Mapping) else None
            ),
            "catalog_download_enabled": (
                catalog_policy.get("download_enabled")
                if isinstance(catalog_policy, Mapping)
                else None
            ),
            "catalog_load_error": catalog_error,
            "records_with_download_or_training": [
                dataset_id
                for dataset_id, record in registry_records.items()
                if record.get("download_executed") is True
                or record.get("training_started") is True
            ],
        },
        "approval_evidence_contract": {
            "production_boolean": "service_exposure_allowed",
            "required_approval_object": "service_exposure_approval",
            "required_fields": list(APPROVAL_OBJECT_FIELDS),
            "external_boolean": "external_exposure_allowed",
            "external_required_approval_object": "external_exposure_approval",
            "rule": "True without documented approval is treated as blocked and fails the audit.",
        },
        "supporting_evidence": supporting,
        "checks": checks,
        "failed_checks": failed_checks,
        "errors": _dedupe(policy_errors + ([service_error] if service_error else [])),
        "blockers": _dedupe(blockers),
        "release_ready": False,
        "user_review_required": True,
    }


def _access_levels_for_source(
    source_rights: Mapping[str, Any],
    *,
    local_decision: Mapping[str, Any],
    production_decision: Mapping[str, Any],
    record: Mapping[str, Any],
) -> tuple[dict[str, Any], bool, bool]:
    local_allowed = local_decision.get("allowed") is True
    license_allows_research = bool(
        record.get("license_verified") is True
        and _permission_state(record.get("training_allowed")) in {
            "allowed",
            "allowed_with_conditions",
        }
        and _permission_state(record.get("evaluation_allowed")) in {
            "allowed",
            "allowed_with_conditions",
        }
    )
    production_policy_allows = production_decision.get("allowed") is True
    production_approval = _valid_approval_object(
        record.get("service_exposure_approval")
    )
    production_approved = production_policy_allows and production_approval
    external_requested = record.get("external_exposure_allowed") is True
    external_approval = _valid_approval_object(
        record.get("external_exposure_approval")
    )
    external_approved = (
        production_approved and external_requested and external_approval
    )

    if production_approved:
        production_status = "approved"
        production_reason = "documented_service_exposure_approval"
    elif production_policy_allows:
        production_status = "blocked_approval_evidence_missing"
        production_reason = "service_exposure_approval_evidence_missing"
    else:
        production_status = "blocked"
        production_reason = production_decision.get("reason") or "not_authorized"

    if external_approved:
        external_status = "approved"
        external_reason = "documented_external_exposure_approval"
    elif not production_approved:
        external_status = "blocked"
        external_reason = "internal_production_not_approved"
    elif not external_requested:
        external_status = "blocked"
        external_reason = "external_exposure_not_authorized"
    else:
        external_status = "blocked_approval_evidence_missing"
        external_reason = "external_exposure_approval_evidence_missing"

    levels = {
        "local_only": {
            "status": "allowed_local_audit" if local_allowed else "blocked",
            "allowed": local_allowed,
            "reason": local_decision.get("reason"),
            "warnings": list(local_decision.get("warnings") or []),
            "scope": "isolated_local_audit_only",
        },
        "internal_research": {
            "status": (
                "license_conditions_met_pending_project_approval"
                if license_allows_research
                else "blocked_pending_license_review"
            ),
            "license_allows_with_conditions": license_allows_research,
            "project_approval_recorded": False,
            "reason": (
                "project_approval_not_recorded"
                if license_allows_research
                else "license_or_use_scope_pending_review"
            ),
            "conditions": [
                token
                for token in source_rights.get("allowed_scope_tokens") or []
                if token.startswith(("training_allowed:", "evaluation_allowed:"))
            ],
        },
        "internal_production": {
            "status": production_status,
            "allowed": production_approved,
            "policy_allows": production_policy_allows,
            "approval_evidence_recorded": production_approval,
            "reason": production_reason,
        },
        "external_exposure": {
            "status": external_status,
            "allowed": external_approved,
            "explicitly_requested": external_requested,
            "approval_evidence_recorded": external_approval,
            "reason": external_reason,
        },
    }
    return levels, production_approved, external_approved


def _highest_approved_level(levels: Mapping[str, Mapping[str, Any]]) -> str:
    for level in reversed(ACCESS_LEVELS):
        if levels.get(level, {}).get("status") == "approved":
            return level
    if levels.get("local_only", {}).get("allowed") is True:
        return "local_only"
    return "none"


def _highest_license_supported_level(
    levels: Mapping[str, Mapping[str, Any]],
) -> str:
    if levels.get("internal_research", {}).get("license_allows_with_conditions") is True:
        return "internal_research"
    if levels.get("local_only", {}).get("allowed") is True:
        return "local_only"
    return "none"


def build_wp5_access_matrix(
    project_root: str | Path,
    wp5_1: Mapping[str, Any],
    wp5_2: Mapping[str, Any],
) -> dict[str, Any]:
    """WP5.3: build the conservative source access and approval matrix."""
    root = Path(project_root).expanduser().resolve()
    registry, _ = _read_payload(root / REGISTRY_REL)
    registry_records: dict[str, Mapping[str, Any]] = {}
    if isinstance(registry, Mapping) and isinstance(registry.get("records"), list):
        registry_records = {
            str(item.get("dataset_id")): item
            for item in registry["records"]
            if isinstance(item, Mapping) and item.get("dataset_id")
        }
    rights_map = {
        str(item.get("dataset_id")): item
        for item in wp5_1.get("sources") or []
        if isinstance(item, Mapping)
    }
    production_map = {
        str(item.get("dataset_id")): item
        for item in wp5_2.get("production_decisions") or []
        if isinstance(item, Mapping)
    }
    local_map = {
        str(item.get("dataset_id")): item
        for item in wp5_2.get("local_audit_decisions") or []
        if isinstance(item, Mapping)
    }
    mcp_tools = {
        str(name): dict(item)
        for name, item in (wp5_2.get("mcp_surface", {}).get("tools") or {}).items()
        if isinstance(item, Mapping)
    }
    tool_map = {
        "materials_project": "query_materials_data",
        "jarvis": "query_jarvis_material",
        "starrydata2": "query_starrydata2_curves",
    }

    source_rows: list[dict[str, Any]] = []
    blockers: list[str] = []
    for dataset_id in SOURCE_ORDER:
        rights = rights_map.get(dataset_id, {})
        record = registry_records.get(dataset_id, {})
        local_decision = local_map.get(dataset_id, {})
        production_decision = production_map.get(dataset_id, {})
        levels, production_approved, external_approved = _access_levels_for_source(
            rights,
            local_decision=local_decision,
            production_decision=production_decision,
            record=record,
        )
        local_allowed = levels["local_only"]["allowed"]
        pending_components = list(
            (rights.get("component_summary") or {}).get("pending_components") or []
        )
        source_blockers = [
            str(token)
            for token in rights.get("pending_or_blocked_scope_tokens") or []
            if not str(token).startswith(
                ("production_service_exposure:", "external_exposure:")
            )
        ]
        source_blockers.extend(
            f"component:{name}:pending_review" for name in pending_components
        )
        if not production_approved:
            source_blockers.append(
                f"production_service_exposure:{levels['internal_production']['reason']}"
            )
        if not external_approved:
            source_blockers.append(
                f"external_exposure:{levels['external_exposure']['reason']}"
            )
        source_blockers = _dedupe(source_blockers)
        blockers.extend(f"{dataset_id}:{item}" for item in source_blockers)

        tool_name = tool_map[dataset_id]
        tool_payload = mcp_tools.get(tool_name, {})
        components = list(rights.get("rights_components") or [])
        source_rows.append(
            {
                "dataset_id": dataset_id,
                "dataset_name": rights.get("dataset_name"),
                "source_url": rights.get("source_url"),
                "version": rights.get("version"),
                "license": {
                    "summary": rights.get("license"),
                    "license_status": rights.get("license_status"),
                    "license_verified": rights.get("license_verified") is True,
                    "review_status": rights.get("review_status"),
                },
                "usage_rights": dict(rights.get("permissions") or {}),
                "image_rights": rights.get("image_rights"),
                "rights_components": components,
                "pending_rights_components": pending_components,
                "access_levels": levels,
                "highest_approved_level": _highest_approved_level(levels),
                "highest_license_supported_level": _highest_license_supported_level(levels),
                "allowed_scope": (
                    (["local_audit_query"] if local_allowed else [])
                    + list(rights.get("allowed_scope_tokens") or [])
                ),
                "prohibited_or_unresolved_scope": source_blockers,
                "display_rights": {
                    "local_audit_display_allowed": local_allowed,
                    "production_service_display_allowed": production_approved,
                    "public_or_external_export_allowed": external_approved,
                    "raw_paper_image_display": (
                        "pending_review" if "raw_paper_images" in pending_components
                        else rights.get("image_rights")
                    ),
                    "basis": "shared External Dataset Registry and source review evidence",
                },
                "api_access": {
                    "upstream_source_url": rights.get("source_url"),
                    "upstream_access_method": rights.get("access_method"),
                    "upstream_access_conditions": dict(
                        rights.get("access_conditions") or {}
                    ),
                    "project_mcp_tool": tool_name,
                    "project_mcp_tool_registered": tool_payload.get("registered") is True,
                    "project_tool_default_access_mode": PRODUCTION_ACCESS_MODE,
                    "project_local_audit_allowed": local_allowed,
                    "project_production_access_allowed": production_approved,
                    "project_external_exposure_allowed": external_approved,
                },
                "production_exposure": {
                    "allowed": production_approved,
                    "status": (
                        "approved"
                        if production_approved
                        else "blocked_for_release"
                    ),
                    "reason": levels["internal_production"]["reason"],
                    "service_exposure_allowed_flag": (
                        record.get("service_exposure_allowed") is True
                    ),
                    "approval_evidence": record.get("service_exposure_approval"),
                },
                "approval_responsibility": _approval_responsibility(
                    record,
                    production_approved=production_approved,
                    external_approved=external_approved,
                ),
                "evidence_sources": {
                    "input_files": rights.get("evidence", {}).get("input_files") or [],
                    "official_evidence": rights.get("evidence", {}).get(
                        "official_evidence"
                    )
                    or [],
                    "unresolved_items": list(rights.get("unresolved_items") or []),
                },
            }
        )

    approved_production = [
        row["dataset_id"]
        for row in source_rows
        if row["production_exposure"]["allowed"] is True
    ]
    approved_external = [
        row["dataset_id"]
        for row in source_rows
        if row["access_levels"]["external_exposure"]["allowed"] is True
    ]
    internal_research_conditional = [
        row["dataset_id"]
        for row in source_rows
        if row["access_levels"]["internal_research"]["status"]
        == "license_conditions_met_pending_project_approval"
    ]
    internal_research_blocked = [
        row["dataset_id"]
        for row in source_rows
        if row["dataset_id"] not in internal_research_conditional
    ]
    local_allowed = [
        row["dataset_id"]
        for row in source_rows
        if row["access_levels"]["local_only"]["allowed"] is True
    ]

    checks = {
        "all_sources_present": all(
            dataset_id in rights_map
            and dataset_id in production_map
            and dataset_id in local_map
            for dataset_id in SOURCE_ORDER
        ),
        "all_sources_have_access_levels": all(
            set(row["access_levels"]) == set(ACCESS_LEVELS) for row in source_rows
        ),
        "all_sources_have_allowed_scope": all(
            bool(row["allowed_scope"]) for row in source_rows
        ),
        "all_sources_have_unresolved_or_blocked_scope": all(
            bool(row["prohibited_or_unresolved_scope"]) for row in source_rows
        ),
        "all_sources_have_approval_responsibility": all(
            bool(row["approval_responsibility"]) for row in source_rows
        ),
        "all_sources_have_evidence_sources": all(
            bool(row["evidence_sources"]["input_files"])
            and bool(row["evidence_sources"]["official_evidence"])
            for row in source_rows
        ),
        "production_exposure_matches_verified_approval": all(
            row["production_exposure"]["allowed"]
            == row["access_levels"]["internal_production"]["allowed"]
            for row in source_rows
        ),
        "external_exposure_requires_production_approval": all(
            not row["access_levels"]["external_exposure"]["allowed"]
            or row["access_levels"]["internal_production"]["allowed"]
            for row in source_rows
        ),
    }
    failed_checks = [name for name, passed in checks.items() if not passed]
    return {
        "schema_version": MATRIX_SCHEMA,
        "status": "access_matrix_complete" if not failed_checks else "access_matrix_failed",
        "ok": not failed_checks,
        "generated_at": _utc_now(),
        "source_count": len(source_rows),
        "access_level_order": list(ACCESS_LEVELS),
        "governance_contract": {
            "fail_closed_when_unclear": True,
            "automatic_level_upgrade_allowed": False,
            "production_requires_license_verification": True,
            "production_requires_service_exposure_approval": True,
            "external_exposure_requires_production_approval": True,
            "approval_object_fields": list(APPROVAL_OBJECT_FIELDS),
            "release_ready_requires_wp7": True,
        },
        "production_access_state": {
            "local_audit_allowed_sources": local_allowed,
            "internal_research_conditional_sources": internal_research_conditional,
            "internal_research_blocked_sources": internal_research_blocked,
            "production_approved_sources": approved_production,
            "production_blocked_sources": [
                source for source in SOURCE_ORDER if source not in approved_production
            ],
            "external_exposure_approved_sources": approved_external,
            "all_sources_production_approved": len(approved_production) == len(SOURCE_ORDER),
            "any_source_production_approved": bool(approved_production),
            "external_exposure_enabled": bool(approved_external),
        },
        "sources": source_rows,
        "checks": checks,
        "failed_checks": failed_checks,
        "blockers": _dedupe(blockers),
        "production_state_modified": False,
        "downloads_performed": False,
        "training_started": False,
        "release_ready": False,
        "user_review_required": True,
    }


def build_wp5_acceptance(
    wp5_1: Mapping[str, Any],
    wp5_2: Mapping[str, Any],
    matrix: Mapping[str, Any],
    artifact_paths: Mapping[str, str],
) -> dict[str, Any]:
    """WP5.3: combine the three audits into the WP5 acceptance decision."""
    state = matrix.get("production_access_state") or {}
    approved = list(state.get("production_approved_sources") or [])
    external = list(state.get("external_exposure_approved_sources") or [])
    checks = {
        **{f"wp5_1:{name}": value for name, value in (wp5_1.get("checks") or {}).items()},
        **{f"wp5_2:{name}": value for name, value in (wp5_2.get("checks") or {}).items()},
        **{f"wp5_3:{name}": value for name, value in (matrix.get("checks") or {}).items()},
        "wp5_1_audit_ok": wp5_1.get("ok") is True,
        "wp5_2_audit_ok": wp5_2.get("ok") is True,
        "access_matrix_ok": matrix.get("ok") is True,
        "all_three_sources_audited": matrix.get("source_count") == len(SOURCE_ORDER),
        "no_production_state_modified": all(
            item.get("production_state_modified") is False
            for item in (wp5_1, wp5_2, matrix)
        ),
        "no_downloads_or_training": all(
            item.get("downloads_performed") is False
            and item.get("training_started") is False
            for item in (wp5_1, wp5_2, matrix)
        ),
    }
    failed_checks = [name for name, passed in checks.items() if not passed]
    if failed_checks:
        status = "wp5_audit_failed"
    elif len(approved) == len(SOURCE_ORDER):
        status = "wp5_audit_complete_all_sources_production_approved"
    elif approved:
        status = "wp5_audit_complete_partial_production_approval"
    else:
        status = "wp5_audit_complete_production_access_blocked"

    blockers = _dedupe(
        list(wp5_1.get("blockers") or [])
        + list(wp5_2.get("blockers") or [])
    )
    return {
        "schema_version": WP5_3_SCHEMA,
        "status": status,
        "ok": not failed_checks,
        "generated_at": _utc_now(),
        "wp5_audit_complete": not failed_checks,
        "wp5_1_source_rights_complete": wp5_1.get("ok") is True,
        "wp5_2_production_gate_complete": wp5_2.get("ok") is True,
        "wp5_3_access_matrix_complete": matrix.get("ok") is True,
        "production_access_summary": state,
        "release_ready": False,
        "production_state_modified": False,
        "downloads_performed": False,
        "training_started": False,
        "external_exposure_enabled": bool(external) or bool(
            state.get("external_exposure_enabled")
        ),
        "checks": checks,
        "failed_checks": failed_checks,
        "blockers": blockers,
        "user_review_required": True,
        "artifacts": dict(artifact_paths),
    }


def _permission_zh(field: str, value: Any) -> str:
    labels = {
        "download_allowed": "下载",
        "training_allowed": "训练",
        "evaluation_allowed": "评估",
        "commercial_use": "商业使用",
        "redistribution": "再分发",
    }
    state = _permission_state(value)
    state_labels = {
        "allowed": "允许",
        "allowed_with_conditions": "允许但需满足条件",
        "restricted_non_commercial": "仅限非商业用途",
        "pending_review": "待复核",
        "prohibited": "禁止",
        "not_applicable": "不适用",
        "unknown": "未知",
    }
    return f"{labels.get(field, field)}：{state_labels.get(state, state)}"


def _level_status_zh(status: str) -> str:
    labels = {
        "allowed_local_audit": "允许（隔离本地审计）",
        "blocked": "阻断",
        "blocked_pending_license_review": "阻断：许可或使用范围待复核",
        "license_conditions_met_pending_project_approval": "许可有条件允许；项目审批未记录",
        "approved": "已批准",
        "blocked_approval_evidence_missing": "阻断：缺少审批证据",
        "blocked_pending_project_approval": "阻断：项目审批未记录",
    }
    return labels.get(status, status)


def _scope_token_zh(token: str) -> str:
    if token == "local_audit_query":
        return "隔离目录内的本地审计查询"
    if token.startswith("license_review_required"):
        return "许可复核"
    if token == "production_exposure_not_authorized":
        return "生产服务暴露未获授权"
    if token == "external_exposure_not_authorized":
        return "外部展示或导出未获授权"
    if token == "service_exposure_approval_evidence_missing":
        return "生产服务暴露审批证据缺失"
    if token.startswith("image_rights:"):
        return "图像权利待复核"
    if token.startswith("production_service_exposure:"):
        reason = token.split(":", 1)[1]
        if reason == "license_review_required":
            return "生产服务暴露阻断：许可待复核"
        if reason == "service_exposure_approval_evidence_missing":
            return "生产服务暴露阻断：审批证据缺失"
        return "生产服务暴露阻断：未获授权"
    if token.startswith("external_exposure:"):
        reason = token.split(":", 1)[1]
        if reason == "internal_production_not_approved":
            return "外部展示或导出阻断：内部生产访问未批准"
        if reason == "external_exposure_approval_evidence_missing":
            return "外部展示或导出阻断：审批证据缺失"
        return "外部展示或导出阻断：未获授权"
    if token.startswith("component:"):
        parts = token.split(":")
        if len(parts) >= 3:
            return f"细分资产 {parts[1]} 的权利待复核"
    labels = {
        "download_allowed": "下载",
        "training_allowed": "训练",
        "evaluation_allowed": "评估",
        "commercial_use": "商业使用",
        "redistribution": "再分发",
    }
    if ":" in token:
        field, state = token.split(":", 1)
        field_label = labels.get(field, field)
        if state == "pending_review":
            return f"{field_label}：待复核"
        if state == "allowed_with_conditions":
            return f"{field_label}：允许但需满足条件"
        if state == "allowed":
            return f"{field_label}：允许"
        if state == "restricted_non_commercial":
            return f"{field_label}：仅限非商业用途"
        if state == "not_authorized":
            return f"{field_label}：未授权"
        return f"{field_label}：{state}"
    return token


def _render_markdown(
    project_root: Path,
    wp5_1: Mapping[str, Any],
    wp5_2: Mapping[str, Any],
    matrix: Mapping[str, Any],
    wp5_3: Mapping[str, Any],
    layout: Mapping[str, Path],
) -> str:
    state = matrix.get("production_access_state") or {}
    approved_sources = list(state.get("production_approved_sources") or [])
    external_sources = list(state.get("external_exposure_approved_sources") or [])
    lines: list[str] = [
        "# Stage 20 WP5：外部材料数据生产访问审计",
        "",
        f"- 审计状态：`{wp5_3.get('status')}`。",
        f"- WP5 审计完成：`{str(wp5_3.get('wp5_audit_complete')).lower()}`。",
        f"- 已批准生产服务暴露：`{len(approved_sources)}/{len(SOURCE_ORDER)}`。",
        f"- 已批准外部展示或导出：`{len(external_sources)}/{len(SOURCE_ORDER)}`。",
        "- 发布就绪：`false`。",
        "- 生产状态已修改：`false`。",
        "- 本轮执行下载或训练：`false`。",
        f"- 审计时间：`{wp5_3.get('generated_at')}`。",
        (
            "- Registry 摘要：`"
            + str((wp5_1.get("registry") or {}).get("declared_digest"))
            + "`。"
        ),
        "",
        "## 结论",
        "",
        "三个现有外部数据源目前都只允许隔离目录内的本地审计。"
        "Materials Project 的许可和复用范围尚未完成复核；"
        "JARVIS 的 JDFT-3D 数据采用 CC BY 4.0，但生产服务暴露尚未批准；"
        "Starrydata2 的官方 CSV 和曲线采用 CC BY 4.0，但原始论文图像与独立人工标注仍待单独确认。",
        "",
        "当前没有数据源获得 `internal_production` 或 `external_exposure` 权限，"
        "生产 API、MCP 工具和外部展示均保持阻断。WP5 审计完成不等于发布门禁通过。",
        "",
        "## 权限分级",
        "",
        "| 数据源 | local_only | internal_research | internal_production | external_exposure | 最高已批准等级 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for source in matrix.get("sources") or []:
        levels = source.get("access_levels") or {}
        lines.append(
            "| "
            + " | ".join(
                [
                    str(source.get("dataset_name") or source.get("dataset_id")),
                    _level_status_zh(str((levels.get("local_only") or {}).get("status"))),
                    _level_status_zh(
                        str((levels.get("internal_research") or {}).get("status"))
                    ),
                    _level_status_zh(
                        str((levels.get("internal_production") or {}).get("status"))
                    ),
                    _level_status_zh(
                        str((levels.get("external_exposure") or {}).get("status"))
                    ),
                    f"`{source.get('highest_approved_level')}`",
                ]
            )
            + " |"
        )

    lines.extend(["", "## 各数据源的使用范围", ""])
    for source in matrix.get("sources") or []:
        dataset_id = str(source.get("dataset_id"))
        rights = next(
            (
                item
                for item in wp5_1.get("sources") or []
                if item.get("dataset_id") == dataset_id
            ),
            {},
        )
        lines.extend(
            [
                f"### {source.get('dataset_name') or dataset_id}",
                "",
                f"- 版本与入口：`{source.get('version')}`；来源：{source.get('source_url')}。",
                "- 允许范围："
                + "；".join(
                    _scope_token_zh(token)
                    for token in source.get("allowed_scope") or []
                )
                + "。",
                "- 禁止或待确认范围："
                + "；".join(
                    _scope_token_zh(token)
                    for token in source.get("prohibited_or_unresolved_scope") or []
                )
                + "。",
                "- 数据展示：生产服务展示 `"
                + str((source.get("display_rights") or {}).get("production_service_display_allowed")).lower()
                + "`；外部展示或导出 `"
                + str((source.get("display_rights") or {}).get("public_or_external_export_allowed")).lower()
                + "`。",
                "- 商业使用与再分发："
                + _permission_zh("commercial_use", (source.get("usage_rights") or {}).get("commercial_use"))
                + "；"
                + _permission_zh("redistribution", (source.get("usage_rights") or {}).get("redistribution"))
                + "。",
                f"- 图像或标注边界：{source.get('image_rights')}",
                "- 官方证据："
                + str(len((source.get("evidence_sources") or {}).get("official_evidence") or []))
                + " 条；详见访问矩阵。",
                "",
            ]
        )

    lines.extend(
        [
            "## WP5.2 生产访问门禁",
            "",
            "| 检查项 | 结果 |",
            "| --- | --- |",
        ]
    )
    for name, passed in (wp5_2.get("checks") or {}).items():
        lines.append(f"| `{name}` | {'通过' if passed else '失败'} |")
    environment_value = (wp5_2.get("runtime_access_mode") or {}).get(
        "environment_value"
    )
    environment_display = (
        f"`{environment_value}`" if environment_value is not None else "未设置"
    )
    lines.extend(
        [
            "",
            f"- 服务默认访问模式：`{wp5_2.get('access_policy_default')}`。",
            f"- 当前进程环境变量 `MATERIALS_DATA_ACCESS_MODE`：{environment_display}。",
            "- 公开 MCP 工具不暴露 `access_mode` 参数，并默认使用 `production`。",
            "- 将 `service_exposure_allowed` 设为 `true` 本身不足以授权暴露；"
            "还必须存在包含审批人、时间、范围和证据 ID 的 `service_exposure_approval`。",
            "",
            "## 审批责任",
            "",
            "| 数据源 | 许可与使用范围 | 生产服务暴露 | 外部展示或导出 | 发布纳入 |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for source in matrix.get("sources") or []:
        responsibilities = source.get("approval_responsibility") or {}
        cells = [
            str(source.get("dataset_name") or source.get("dataset_id")),
            str((responsibilities.get("license_and_usage_scope") or {}).get("responsibility")),
            str((responsibilities.get("production_service_exposure") or {}).get("responsibility")),
            str((responsibilities.get("external_display_or_export") or {}).get("responsibility")),
            str((responsibilities.get("release_inclusion") or {}).get("responsibility")),
        ]
        lines.append("| " + " | ".join(cells) + " |")

    lines.extend(["", "## 阻断项", ""])
    for blocker in wp5_3.get("blockers") or []:
        lines.append(f"- `{blocker}`")

    lines.extend(
        [
            "",
            "## 关闭条件",
            "",
            "1. Materials Project：确认适用产品条款、商业使用、训练、评估和再分发范围，完成许可复核。",
            "2. JARVIS：明确只暴露已审查的 JARVIS-DFT 3D 数据范围，完成 `ehull` 单位复核并批准服务暴露。",
            "3. Starrydata2：保持曲线与 CSV 的使用边界，另行确认原始论文图像和独立人工标注权利，再审批服务暴露。",
            "4. 生产服务：补充服务暴露审批对象，并完成认证、限流、日志、缓存保留和撤回机制审查。",
            "5. 任何状态变化都必须更新共享 Registry 和证据，重新运行 WP5、Stage 19 及 WP7；发布前仍需正式 Release Manifest 和人工发布审批。",
            "",
            "## 复现",
            "",
            "```bash",
            '"$MATERIAL_AGENT_PYTHON" scripts/run_stage20_wp5_audit.py --overwrite --json',
            '"$MATERIAL_AGENT_PYTHON" -m pytest -q agent/tests/test_stage20_wp5_data_access.py',
            "```",
            "",
            "生成文件：",
            "",
            f"- `{_relative_artifact(project_root, layout['wp5_1'])}`",
            f"- `{_relative_artifact(project_root, layout['wp5_2'])}`",
            f"- `{_relative_artifact(project_root, layout['wp5_3'])}`",
            f"- `{_relative_artifact(project_root, layout['matrix'])}`",
            f"- `{_relative_artifact(project_root, layout['markdown'])}`",
            "",
        ]
    )
    return "\n".join(lines)


def _artifact_record(root: Path, path: Path) -> dict[str, str]:
    return {"path": _relative_artifact(root, path)}


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def run_stage20_wp5_data_access_audit(
    project_root: str | Path,
    *,
    output_dir: str | Path | None = None,
    final_output_dir: str | Path | None = None,
    overwrite: bool = False,
    write_outputs: bool = True,
) -> dict[str, Any]:
    """Run WP5.1-WP5.3 and optionally write the audit artifacts."""
    root = Path(project_root).expanduser().resolve()
    if not root.is_dir():
        raise Stage20WP5DataAccessError("project_root_missing")
    layout = _resolve_output_layout(
        root,
        output_dir=output_dir,
        final_output_dir=final_output_dir,
    )
    if write_outputs and not overwrite:
        existing = [path for path in layout.values() if path.exists()]
        if existing:
            raise Stage20WP5DataAccessError(
                "output_already_exists:"
                + ",".join(_relative_artifact(root, path) for path in existing)
            )

    wp5_1 = audit_wp5_source_rights(root)
    wp5_2 = audit_wp5_production_gates(root)
    matrix = build_wp5_access_matrix(root, wp5_1, wp5_2)
    artifact_paths = {
        "wp5_1_source_rights_audit": _artifact_record(root, layout["wp5_1"]),
        "wp5_2_production_gate_audit": _artifact_record(root, layout["wp5_2"]),
        "wp5_data_access_matrix": _artifact_record(root, layout["matrix"]),
        "wp5_3_acceptance": _artifact_record(root, layout["wp5_3"]),
        "data_production_access_audit": _artifact_record(root, layout["markdown"]),
    }
    matrix["source_report_digests"] = {
        "wp5_1": stable_sha256(wp5_1),
        "wp5_2": stable_sha256(wp5_2),
    }
    wp5_3 = build_wp5_acceptance(wp5_1, wp5_2, matrix, artifact_paths)
    markdown = _render_markdown(root, wp5_1, wp5_2, matrix, wp5_3, layout)

    wp5_1_text = _json_text(wp5_1)
    wp5_2_text = _json_text(wp5_2)
    matrix_text = _json_text(matrix)
    markdown_bytes = markdown.encode("utf-8")
    wp5_3["artifacts"]["wp5_1_source_rights_audit"]["sha256"] = _sha256_bytes(
        wp5_1_text.encode("utf-8")
    )
    wp5_3["artifacts"]["wp5_2_production_gate_audit"]["sha256"] = _sha256_bytes(
        wp5_2_text.encode("utf-8")
    )
    wp5_3["artifacts"]["wp5_data_access_matrix"]["sha256"] = _sha256_bytes(
        matrix_text.encode("utf-8")
    )
    wp5_3["artifacts"]["data_production_access_audit"]["sha256"] = _sha256_bytes(
        markdown_bytes
    )
    wp5_3_text = _json_text(wp5_3)

    if write_outputs:
        _write_text_atomic(layout["wp5_1"], wp5_1_text)
        _write_text_atomic(layout["wp5_2"], wp5_2_text)
        _write_text_atomic(layout["wp5_3"], wp5_3_text)
        _write_text_atomic(layout["matrix"], matrix_text)
        _write_text_atomic(layout["markdown"], markdown)

    return {
        "schema_version": WP5_3_SCHEMA,
        "status": wp5_3["status"],
        "ok": wp5_3["ok"],
        "generated_at": wp5_3["generated_at"],
        "wp5_audit_complete": wp5_3["wp5_audit_complete"],
        "wp5_1_ok": wp5_1["ok"],
        "wp5_1_status": wp5_1["status"],
        "wp5_2_ok": wp5_2["ok"],
        "wp5_2_status": wp5_2["status"],
        "matrix_ok": matrix["ok"],
        "matrix_status": matrix["status"],
        "production_access_state": matrix["production_access_state"],
        "release_ready": False,
        "production_state_modified": False,
        "downloads_performed": False,
        "training_started": False,
        "checks": wp5_3["checks"],
        "failed_checks": wp5_3["failed_checks"],
        "blockers": wp5_3["blockers"],
        "artifacts": wp5_3["artifacts"],
        "user_review_required": True,
    }


__all__ = [
    "ACCESS_LEVELS",
    "ACCESS_MODE_ENV",
    "AUDIT_MARKDOWN_NAME",
    "DEFAULT_FINAL_OUTPUT_DIR_REL",
    "DEFAULT_OUTPUT_DIR_REL",
    "MATRIX_NAME",
    "MATRIX_SCHEMA",
    "PUBLIC_DATA_TOOLS",
    "REGISTRY_REL",
    "RIGHTS_COMPARE_FIELDS",
    "SOURCE_ORDER",
    "Stage20WP5DataAccessError",
    "WP5_1_SCHEMA",
    "WP5_2_SCHEMA",
    "WP5_3_SCHEMA",
    "audit_wp5_production_gates",
    "audit_wp5_source_rights",
    "build_wp5_acceptance",
    "build_wp5_access_matrix",
    "run_stage20_wp5_data_access_audit",
]
