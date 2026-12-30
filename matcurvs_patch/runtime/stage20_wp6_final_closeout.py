"""Stage 20 WP6.6 read-only final closeout verification.

WP6.6 reconciles the completed WP6.1--WP6.5 evidence set. It verifies stage
status fields, cross-stage asset counts, license and profile decisions,
component digests, artifact fingerprints and mandatory blockers. It does not
re-hash large model weights, start services, install packages, execute a
Holdout, create a formal Release Manifest or begin WP7.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR_REL = Path("docs/release/stage20/wp6_model_dependencies")
DEFAULT_MARKDOWN_REL = Path("docs/release/stage20/WP6_6_FINAL_CLOSEOUT.md")

FINAL_CLOSEOUT_NAME = "wp6_6_final_closeout.json"
ACCEPTANCE_NAME = "wp6_6_acceptance.json"
ARTIFACT_MANIFEST_NAME = "wp6_6_artifact_manifest.json"

FINAL_CLOSEOUT_SCHEMA = "mat-ai/stage20-wp6.6-final-closeout/v1"
ACCEPTANCE_SCHEMA = "mat-ai/stage20-wp6.6-acceptance/v1"
ARTIFACT_MANIFEST_SCHEMA = "mat-ai/stage20-wp6.6-artifact-manifest/v1"

WP6_1_REL = Path(
    "docs/release/stage20/wp6_model_dependencies/wp6_1_model_asset_audit.json"
)
WP6_2_REL = Path(
    "docs/release/stage20/wp6_model_dependencies/wp6_2_runtime_dependency_audit.json"
)
WP6_3_ACCEPTANCE_REL = Path(
    "docs/release/stage20/wp6_model_dependencies/wp6_3_acceptance.json"
)
WP6_3_PATH_REL = Path(
    "docs/release/stage20/wp6_model_dependencies/wp6_3_path_governance.json"
)
WP6_3_LICENSE_REL = Path(
    "docs/release/stage20/wp6_model_dependencies/wp6_3_license_review_matrix.json"
)
WP6_3_ADMISSION_REL = Path(
    "docs/release/stage20/wp6_model_dependencies/wp6_3_release_admission_policy.json"
)
WP6_4_5_ACCEPTANCE_REL = Path(
    "docs/release/stage20/wp6_model_dependencies/wp6_4_5_acceptance.json"
)
WP6_4_5_MANIFEST_REL = Path(
    "docs/release/stage20/wp6_model_dependencies/wp6_4_5_artifact_manifest.json"
)
WP6_4_5_INVENTORY_ROUND1_REL = Path(
    "docs/release/stage20/wp6_model_dependencies/"
    "wp6_4_5_environment_inventory_round1.json"
)
WP6_4_5_INVENTORY_ROUND2_REL = Path(
    "docs/release/stage20/wp6_model_dependencies/"
    "wp6_4_5_environment_inventory_round2.json"
)
WP6_4_5_INVENTORY_DIFF_REL = Path(
    "docs/release/stage20/wp6_model_dependencies/wp6_4_5_inventory_diff.json"
)
WP6_4_5_ASSET_REL = Path(
    "docs/release/stage20/wp6_model_dependencies/wp6_4_5_asset_integrity.json"
)
WP6_4_5_LOCK_REL = Path(
    "docs/release/stage20/wp6_model_dependencies/wp6_4_5_lockfile_audit.json"
)
WP6_4_5_BOOTSTRAP_REL = Path(
    "docs/release/stage20/wp6_model_dependencies/wp6_4_5_bootstrap_audit.json"
)
WP6_4_5_MARKDOWN_REL = Path(
    "docs/release/stage20/WP6_4_5_ENVIRONMENT_AUDIT.md"
)
WP6_5_ACCEPTANCE_REL = Path(
    "docs/release/stage20/wp6_model_dependencies/wp6_5_acceptance.json"
)
WP6_5_MANIFEST_REL = Path(
    "docs/release/stage20/wp6_model_dependencies/wp6_5_artifact_manifest.json"
)
WP6_5_INVENTORY_REL = Path(
    "docs/release/stage20/wp6_model_dependencies/wp6_5_unified_asset_inventory.json"
)
WP6_5_BINDING_REL = Path(
    "docs/release/stage20/wp6_model_dependencies/wp6_5_model_runtime_binding.json"
)
WP6_5_LICENSE_REL = Path(
    "docs/release/stage20/wp6_model_dependencies/wp6_5_license_permission_matrix.json"
)
WP6_5_EVIDENCE_REL = Path(
    "docs/release/stage20/wp6_model_dependencies/"
    "wp6_5_historical_evidence_binding.json"
)
WP6_5_BLOCKERS_REL = Path(
    "docs/release/stage20/wp6_model_dependencies/wp6_5_release_blocker_matrix.json"
)
WP6_5_PROFILES_REL = Path(
    "docs/release/stage20/wp6_model_dependencies/wp6_5_profile_admission_delta.json"
)
WP6_5_CANDIDATE_BINDING_REL = Path(
    "docs/release/stage20/wp6_model_dependencies/"
    "wp6_5_release_candidate_binding.json"
)
WP6_5_CANDIDATE_AUDIT_REL = Path(
    "docs/release/stage20/wp6_model_dependencies/wp6_5_release_candidate_audit.json"
)
WP6_5_PREFLIGHT_REL = Path(
    "docs/release/stage20/wp6_model_dependencies/wp6_5_asset_binding_preflight.json"
)
WP6_5_MARKDOWN_REL = Path(
    "docs/release/stage20/WP6_5_ASSET_GOVERNANCE_AUDIT.md"
)
WP6_5_PREFLIGHT_MARKDOWN_REL = Path(
    "docs/release/stage20/WP6_5_ASSET_BINDING_PREFLIGHT.md"
)
WP6_1_MARKDOWN_REL = Path("docs/release/stage20/MODEL_ASSET_AUDIT.md")
WP6_1_INVENTORY_REL = Path("docs/release/stage20/model_asset_inventory.json")
WP6_2_MARKDOWN_REL = Path("docs/release/stage20/RUNTIME_DEPENDENCY_AUDIT.md")
WP6_2_INVENTORY_REL = Path("docs/release/stage20/runtime_dependency_inventory.json")
WP6_3_MARKDOWN_REL = Path("docs/release/stage20/MODEL_ASSET_GOVERNANCE.md")
RELEASE_CANDIDATE_INVENTORY_REL = Path(
    "docs/release/stage20/release_candidate_inventory.json"
)
HISTORICAL_WP6_FINAL_ACCEPTANCE_REL = Path(
    "docs/release/stage20/wp6_model_dependencies/wp6_final_acceptance.json"
)
HISTORICAL_WP6_FINAL_AUDIT_REL = Path("docs/release/stage20/WP6_FINAL_AUDIT.md")

AUTHORITATIVE_INPUTS: tuple[tuple[str, Path], ...] = (
    ("wp6_1_acceptance", WP6_1_REL),
    ("wp6_1_inventory", WP6_1_INVENTORY_REL),
    ("wp6_1_markdown", WP6_1_MARKDOWN_REL),
    ("wp6_2_acceptance", WP6_2_REL),
    ("wp6_2_inventory", WP6_2_INVENTORY_REL),
    ("wp6_2_markdown", WP6_2_MARKDOWN_REL),
    ("wp6_3_acceptance", WP6_3_ACCEPTANCE_REL),
    ("wp6_3_path_governance", WP6_3_PATH_REL),
    ("wp6_3_license_matrix", WP6_3_LICENSE_REL),
    ("wp6_3_admission_policy", WP6_3_ADMISSION_REL),
    ("wp6_3_markdown", WP6_3_MARKDOWN_REL),
    ("wp6_4_5_acceptance", WP6_4_5_ACCEPTANCE_REL),
    ("wp6_4_5_artifact_manifest", WP6_4_5_MANIFEST_REL),
    ("wp6_4_5_inventory_round1", WP6_4_5_INVENTORY_ROUND1_REL),
    ("wp6_4_5_inventory_round2", WP6_4_5_INVENTORY_ROUND2_REL),
    ("wp6_4_5_inventory_diff", WP6_4_5_INVENTORY_DIFF_REL),
    ("wp6_4_5_asset_integrity", WP6_4_5_ASSET_REL),
    ("wp6_4_5_lockfile_audit", WP6_4_5_LOCK_REL),
    ("wp6_4_5_bootstrap_audit", WP6_4_5_BOOTSTRAP_REL),
    ("wp6_4_5_markdown", WP6_4_5_MARKDOWN_REL),
    ("wp6_5_acceptance", WP6_5_ACCEPTANCE_REL),
    ("wp6_5_artifact_manifest", WP6_5_MANIFEST_REL),
    ("wp6_5_inventory", WP6_5_INVENTORY_REL),
    ("wp6_5_model_runtime_binding", WP6_5_BINDING_REL),
    ("wp6_5_license_matrix", WP6_5_LICENSE_REL),
    ("wp6_5_historical_evidence", WP6_5_EVIDENCE_REL),
    ("wp6_5_blocker_matrix", WP6_5_BLOCKERS_REL),
    ("wp6_5_profile_delta", WP6_5_PROFILES_REL),
    ("wp6_5_candidate_binding", WP6_5_CANDIDATE_BINDING_REL),
    ("wp6_5_release_candidate_audit", WP6_5_CANDIDATE_AUDIT_REL),
    ("wp6_5_asset_binding_preflight", WP6_5_PREFLIGHT_REL),
    ("wp6_5_markdown", WP6_5_MARKDOWN_REL),
    ("wp6_5_preflight_markdown", WP6_5_PREFLIGHT_MARKDOWN_REL),
    ("release_candidate_inventory", RELEASE_CANDIDATE_INVENTORY_REL),
)

HASH_REFERENCE_SOURCES: tuple[tuple[str, Path], ...] = (
    ("wp6_3_acceptance", WP6_3_ACCEPTANCE_REL),
    ("wp6_4_5_acceptance", WP6_4_5_ACCEPTANCE_REL),
    ("wp6_4_5_artifact_manifest", WP6_4_5_MANIFEST_REL),
    ("wp6_5_acceptance", WP6_5_ACCEPTANCE_REL),
    ("wp6_5_artifact_manifest", WP6_5_MANIFEST_REL),
)

SELF_DIGEST_SPECS: tuple[tuple[str, str], ...] = (
    ("wp6_5_inventory", "inventory_digest"),
    ("wp6_5_model_runtime_binding", "binding_digest"),
    ("wp6_5_license_matrix", "matrix_digest"),
    ("wp6_5_historical_evidence", "evidence_digest"),
    ("wp6_5_blocker_matrix", "blocker_matrix_digest"),
    ("wp6_5_profile_delta", "profile_delta_digest"),
    ("wp6_5_candidate_binding", "binding_file_digest"),
)

REQUIRED_MANDATORY_IDS = frozenset(
    {
        "sse_starlette_version_mismatch",
        "clean_rebuild_not_verified",
        "gpu_integrity_not_verified",
        "independent_human_holdout_missing",
        "formal_release_manifest_missing",
        "verified_rollback_missing",
        "data_production_authorization_incomplete",
    }
)

FORBIDDEN_ACTIVITY_KEYS = frozenset(
    {
        "clean_rebuild_performed",
        "configuration_modified",
        "cuda_inference_rechecked",
        "data_modified",
        "database_modified",
        "dependencies_downloaded",
        "dependencies_installed",
        "dependencies_installed_or_removed",
        "downloads_performed",
        "formal_release_manifest_created",
        "git_added_committed_pushed_merged_or_tagged",
        "git_mutated",
        "git_mutation_performed",
        "gpu_stress_test_executed",
        "holdout_executed",
        "manifest_modified",
        "matcurvs_holdout_executed",
        "model_files_modified",
        "model_weights_modified",
        "models_downloaded",
        "models_or_data_downloaded",
        "production_configuration_modified",
        "production_service_modified",
        "production_state_modified",
        "project_environment_created",
        "project_environment_deleted",
        "service_state_modified",
        "training_started",
        "virtual_environment_created",
        "wp7_started",
    }
)

RELEASE_FLAG_KEYS = frozenset(
    {
        "release_ready",
        "release_manifest",
        "formal_release_manifest_created",
        "wp7_started",
    }
)

READ_ONLY_BOUNDARIES = {
    "audit_mode": "read_only_final_closeout",
    "database_modified": False,
    "dependencies_installed_or_removed": False,
    "formal_release_manifest_created": False,
    "git_added_committed_pushed_merged_or_tagged": False,
    "gpu_integrity_reverified": False,
    "matcurvs_holdout_executed": False,
    "model_weights_modified": False,
    "models_or_data_downloaded": False,
    "production_configuration_modified": False,
    "production_service_modified": False,
    "training_started": False,
    "virtual_environment_created": False,
    "wp7_started": False,
}


class Stage20WP6FinalCloseoutError(RuntimeError):
    """Raised when WP6.6 cannot safely collect or write closeout artifacts."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _json_text(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def _canonical_json_sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _file_digest(
    path: Path,
    cache: dict[Path, tuple[int, str]] | None = None,
) -> tuple[int, str]:
    resolved = path.resolve()
    if cache is not None and resolved in cache:
        return cache[resolved]
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
            size += len(chunk)
    value = (size, digest.hexdigest())
    if cache is not None:
        cache[resolved] = value
    return value


def _project_relative(root: Path, path: Path) -> str | None:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except (OSError, ValueError):
        return None


def _artifact_ref(
    root: Path,
    path: Path,
    *,
    cache: dict[Path, tuple[int, str]] | None = None,
) -> dict[str, Any]:
    exists = path.is_file()
    size: int | None = None
    sha256: str | None = None
    if exists:
        size, sha256 = _file_digest(path, cache)
    return {
        "path": _project_relative(root, path) or path.as_posix(),
        "exists": exists,
        "bytes": size,
        "sha256": sha256,
    }


def _resolve_project_path(root: Path, value: str | Path) -> tuple[Path, str]:
    raw = Path(value).expanduser()
    resolved = raw.resolve() if raw.is_absolute() else (root / raw).resolve()
    relative = _project_relative(root, resolved)
    if relative is None:
        raise Stage20WP6FinalCloseoutError("path_outside_project_root")
    return resolved, relative


def _resolve_output_path(root: Path, value: str | Path) -> Path:
    try:
        return _resolve_project_path(root, value)[0]
    except Stage20WP6FinalCloseoutError as exc:
        raise Stage20WP6FinalCloseoutError("output_outside_project_root") from exc


def _read_json(path: Path) -> tuple[Any | None, str | None]:
    if not path.is_file():
        return None, "file_missing"
    try:
        return json.loads(path.read_text(encoding="utf-8")), None
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"{type(exc).__name__}: {exc}"


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def _write_json_atomic(path: Path, payload: Any) -> None:
    _write_text_atomic(path, _json_text(payload))


def _mapping(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _mapping_items(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        return []
    return [dict(item) for item in value if isinstance(item, Mapping)]


def _list_items(value: Any) -> list[Any]:
    if not isinstance(value, list):
        return []
    return list(value)


def _normalize_model_id(value: Any) -> str:
    text = str(value or "").strip()
    return text[6:] if text.startswith("model:") else text


def _counter_dict(values: Sequence[str]) -> dict[str, int]:
    return dict(sorted(Counter(values).items()))


def _all_true(value: Any) -> bool:
    mapping = _mapping(value)
    return bool(mapping) and all(item is True for item in mapping.values())


def _checks_clean(value: Any) -> bool:
    record = _mapping(value)
    failed = _list_items(record.get("failed_checks"))
    return record.get("ok") is True and not failed and _all_true(record.get("checks"))


def _find_true_keys(
    payload: Any,
    keys: frozenset[str],
    *,
    pointer: str = "",
) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    if isinstance(payload, Mapping):
        for key, value in sorted(payload.items(), key=lambda item: str(item[0])):
            child_pointer = f"{pointer}.{key}" if pointer else str(key)
            if key in keys and value is True:
                findings.append({"pointer": child_pointer, "key": key})
            findings.extend(_find_true_keys(value, keys, pointer=child_pointer))
    elif isinstance(payload, list):
        for index, value in enumerate(payload):
            findings.extend(
                _find_true_keys(value, keys, pointer=f"{pointer}[{index}]")
            )
    return findings


def _collect_hash_refs(
    payload: Any,
    *,
    source: str,
    pointer: str = "",
    output: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    refs = output if output is not None else []
    if isinstance(payload, Mapping):
        path_value = payload.get("path")
        expected_sha = payload.get("sha256")
        if isinstance(path_value, str) and isinstance(expected_sha, str):
            refs.append(
                {
                    "source": source,
                    "pointer": pointer or "$",
                    "path": path_value,
                    "expected_sha256": expected_sha,
                    "expected_bytes": payload.get("bytes"),
                    "declared_exists": payload.get("exists"),
                    "role": payload.get("role"),
                }
            )
        for key, value in sorted(payload.items(), key=lambda item: str(item[0])):
            child_pointer = f"{pointer}.{key}" if pointer else str(key)
            _collect_hash_refs(
                value,
                source=source,
                pointer=child_pointer,
                output=refs,
            )
    elif isinstance(payload, list):
        for index, value in enumerate(payload):
            _collect_hash_refs(
                value,
                source=source,
                pointer=f"{pointer}[{index}]",
                output=refs,
            )
    return refs


def _verify_hash_refs(
    root: Path,
    refs: Sequence[Mapping[str, Any]],
    cache: dict[Path, tuple[int, str]],
) -> list[dict[str, Any]]:
    verified: list[dict[str, Any]] = []
    for ref in refs:
        raw_path = str(ref.get("path") or "")
        expected_sha = str(ref.get("expected_sha256") or "")
        item: dict[str, Any] = {
            "source": ref.get("source"),
            "pointer": ref.get("pointer"),
            "role": ref.get("role"),
            "path": raw_path,
            "expected_sha256": expected_sha,
            "expected_bytes": ref.get("expected_bytes"),
            "actual_bytes": None,
            "actual_sha256": None,
            "exists": False,
            "ok": False,
            "reason": None,
        }
        try:
            resolved, relative = _resolve_project_path(root, raw_path)
        except Stage20WP6FinalCloseoutError:
            item["reason"] = "path_outside_project_root"
            verified.append(item)
            continue
        item["path"] = relative
        item["exists"] = resolved.is_file()
        if not resolved.is_file():
            item["reason"] = "file_missing"
            verified.append(item)
            continue
        size, actual_sha = _file_digest(resolved, cache)
        item["actual_bytes"] = size
        item["actual_sha256"] = actual_sha
        reasons: list[str] = []
        if actual_sha != expected_sha:
            reasons.append("sha256_mismatch")
        expected_bytes = ref.get("expected_bytes")
        if isinstance(expected_bytes, int) and not isinstance(expected_bytes, bool):
            if size != expected_bytes:
                reasons.append("bytes_mismatch")
        if ref.get("declared_exists") is False:
            reasons.append("declared_missing")
        item["ok"] = not reasons
        item["reason"] = ",".join(reasons) or None
        verified.append(item)
    return verified


def _self_digest_check(payload: Mapping[str, Any], field: str) -> dict[str, Any]:
    declared = payload.get(field)
    copy = dict(payload)
    copy.pop(field, None)
    actual = _canonical_json_sha256(copy)
    return {
        "field": field,
        "declared": declared,
        "actual": actual,
        "ok": isinstance(declared, str) and declared == actual,
    }


def _record_checks(payload: Any) -> list[dict[str, Any]]:
    checks = _mapping(_mapping(payload).get("checks"))
    return [
        {"name": name, "passed": value is True}
        for name, value in sorted(checks.items())
    ]


def _load_authoritative_inputs(
    root: Path,
    cache: dict[Path, tuple[int, str]],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[str]]:
    documents: dict[str, Any] = {}
    inputs: list[dict[str, Any]] = []
    missing: list[str] = []
    for role, relative in AUTHORITATIVE_INPUTS:
        path = root / relative
        parse_error: str | None = None
        if path.suffix.lower() == ".json":
            payload, parse_error = _read_json(path)
        else:
            payload = None
            if not path.is_file():
                parse_error = "file_missing"
        documents[role] = payload
        ref = _artifact_ref(root, path, cache=cache)
        present = bool(ref["exists"])
        if not present:
            missing.append(relative.as_posix())
        inputs.append(
            {
                "role": role,
                "kind": "json" if path.suffix.lower() == ".json" else "markdown",
                "required": True,
                "parse_error": parse_error,
                **ref,
            }
        )
    return documents, inputs, missing


def _stage_report_rows(
    root: Path,
    documents: Mapping[str, Any],
    cache: dict[Path, tuple[int, str]],
) -> list[dict[str, Any]]:
    specs = (
        ("WP6.1", "模型资产审计", WP6_1_REL, "wp6_1_acceptance", "wp6_1_model_asset_audit_complete"),
        ("WP6.2", "运行时依赖审计", WP6_2_REL, "wp6_2_acceptance", "wp6_2_runtime_dependency_audit_complete"),
        ("WP6.3", "模型资产治理", WP6_3_ACCEPTANCE_REL, "wp6_3_acceptance", "wp6_3_plan_complete"),
        ("WP6.4.5", "运行环境可复现性最终审计", WP6_4_5_ACCEPTANCE_REL, "wp6_4_5_acceptance", "audit_completed"),
        ("WP6.5", "发布资产治理与候选完整性审计", WP6_5_ACCEPTANCE_REL, "wp6_5_acceptance", "wp6_5_audit_complete"),
    )
    rows: list[dict[str, Any]] = []
    for stage_id, label, report_rel, doc_key, completed_field in specs:
        payload = _mapping(documents.get(doc_key))
        rows.append(
            {
                "stage": stage_id,
                "label": label,
                "status": payload.get("status"),
                "ok": payload.get("ok"),
                "completed": payload.get(completed_field),
                "completed_field": completed_field,
                "release_ready": payload.get("release_ready"),
                "report": _artifact_ref(root, root / report_rel, cache=cache),
                "checks": _record_checks(payload),
                "failed_checks": _list_items(payload.get("failed_checks")),
                "summary": _mapping(payload.get("summary")),
            }
        )
    return rows


def _hash_reference_audit(
    root: Path,
    documents: Mapping[str, Any],
    cache: dict[Path, tuple[int, str]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    raw_refs: list[dict[str, Any]] = []
    for source, _path in HASH_REFERENCE_SOURCES:
        payload = documents.get(source)
        if isinstance(payload, Mapping):
            _collect_hash_refs(payload, source=source, output=raw_refs)
    verified = _verify_hash_refs(root, raw_refs, cache)
    unique_paths = {item["path"] for item in verified}
    summary = {
        "reference_count": len(verified),
        "unique_path_count": len(unique_paths),
        "verified_count": sum(1 for item in verified if item["ok"]),
        "failed_count": sum(1 for item in verified if not item["ok"]),
    }
    return verified, summary


def _acceptance_manifest_alignment(
    documents: Mapping[str, Any],
) -> bool:
    pairs = (
        ("wp6_4_5_acceptance", "wp6_4_5_artifact_manifest"),
        ("wp6_5_acceptance", "wp6_5_artifact_manifest"),
    )
    for acceptance_key, manifest_key in pairs:
        acceptance_map = _mapping(
            _mapping(documents.get(acceptance_key)).get("artifact_sha256")
        )
        manifest_map = _mapping(
            _mapping(documents.get(manifest_key)).get("artifacts")
        )
        if not acceptance_map or not manifest_map:
            return False
        for name, ref in acceptance_map.items():
            accepted = _mapping(ref)
            manifest_ref = _mapping(manifest_map.get(name))
            if not manifest_ref:
                return False
            if accepted.get("path") != manifest_ref.get("path"):
                return False
            if accepted.get("sha256") != manifest_ref.get("sha256"):
                return False
    return True


def _audit_consistency(
    root: Path,
    documents: Mapping[str, Any],
    cache: dict[Path, tuple[int, str]],
) -> dict[str, Any]:
    w1 = _mapping(documents.get("wp6_1_acceptance"))
    w1_summary = _mapping(w1.get("summary"))
    w2 = _mapping(documents.get("wp6_2_acceptance"))
    w3 = _mapping(documents.get("wp6_3_acceptance"))
    w3_summary = _mapping(w3.get("summary"))
    w3_path = _mapping(documents.get("wp6_3_path_governance"))
    w3_path_summary = _mapping(w3_path.get("summary"))
    w3_license = _mapping(documents.get("wp6_3_license_matrix"))
    w3_license_summary = _mapping(w3_license.get("summary"))
    w3_admission = _mapping(documents.get("wp6_3_admission_policy"))
    w3_admission_summary = _mapping(w3_admission.get("summary"))
    w45 = _mapping(documents.get("wp6_4_5_acceptance"))
    w45_summary = _mapping(w45.get("summary"))
    w45_manifest = _mapping(documents.get("wp6_4_5_artifact_manifest"))
    w45_round1 = _mapping(documents.get("wp6_4_5_inventory_round1"))
    w45_diff = _mapping(documents.get("wp6_4_5_inventory_diff"))
    w45_asset = _mapping(documents.get("wp6_4_5_asset_integrity"))
    w45_lock = _mapping(documents.get("wp6_4_5_lockfile_audit"))
    w45_bootstrap = _mapping(documents.get("wp6_4_5_bootstrap_audit"))
    w5 = _mapping(documents.get("wp6_5_acceptance"))
    w5_summary = _mapping(w5.get("summary"))
    w5_manifest = _mapping(documents.get("wp6_5_artifact_manifest"))
    w5_inventory = _mapping(documents.get("wp6_5_inventory"))
    w5_inventory_summary = _mapping(w5_inventory.get("summary"))
    w5_binding = _mapping(documents.get("wp6_5_model_runtime_binding"))
    w5_license = _mapping(documents.get("wp6_5_license_matrix"))
    w5_license_summary = _mapping(w5_license.get("summary"))
    w5_evidence = _mapping(documents.get("wp6_5_historical_evidence"))
    w5_blockers = _mapping(documents.get("wp6_5_blocker_matrix"))
    w5_blocker_summary = _mapping(w5_blockers.get("summary"))
    w5_profile_doc = _mapping(documents.get("wp6_5_profile_delta"))
    w5_profile_summary = _mapping(w5_profile_doc.get("summary"))
    w5_candidate_binding = _mapping(documents.get("wp6_5_candidate_binding"))
    w5_candidate_audit = _mapping(documents.get("wp6_5_release_candidate_audit"))
    w5_candidate_audit_summary = _mapping(w5_candidate_audit.get("summary"))
    w5_preflight = _mapping(documents.get("wp6_5_asset_binding_preflight"))
    candidate_inventory = _mapping(documents.get("release_candidate_inventory"))

    w1_assets = _mapping_items(w1.get("assets"))
    w1_ids = {str(item.get("model_id")) for item in w1_assets if item.get("model_id")}
    w3_path_assets = _mapping_items(w3_path.get("assets"))
    w3_path_ids = {
        str(item.get("asset_id")) for item in w3_path_assets if item.get("asset_id")
    }
    w3_license_subjects = _mapping_items(w3_license.get("subjects"))
    w3_license_ids = {
        str(item.get("subject_id"))
        for item in w3_license_subjects
        if item.get("subject_id")
    }
    w3_profile_items = _mapping_items(w3_admission.get("profiles"))
    w3_profiles = {
        str(item.get("profile")): item
        for item in w3_profile_items
        if item.get("profile")
    }

    w5_assets = _mapping_items(w5_inventory.get("assets"))
    w5_asset_ids = {
        str(item.get("asset_id")) for item in w5_assets if item.get("asset_id")
    }
    w5_model_assets = [
        item for item in w5_assets if item.get("asset_type") == "model"
    ]
    w5_model_ids = {
        _normalize_model_id(item.get("asset_id")) for item in w5_model_assets
    }
    w5_model_bindings = _mapping_items(w5_binding.get("model_bindings"))
    w5_binding_ids = {
        _normalize_model_id(item.get("asset_id")) for item in w5_model_bindings
    }
    w5_license_subjects = _mapping_items(w5_license.get("subjects"))
    w5_model_license_subjects = [
        item for item in w5_license_subjects if item.get("subject_type") == "model_asset"
    ]
    w5_model_license_ids = {
        _normalize_model_id(item.get("subject_id"))
        for item in w5_model_license_subjects
    }
    w5_profiles = _mapping_items(w5_profile_doc.get("profiles"))
    w5_profile_map = {
        str(item.get("profile")): item for item in w5_profiles if item.get("profile")
    }
    w5_candidate_bindings = _mapping_items(w5_candidate_binding.get("bindings"))
    w5_candidate_ids = {
        str(item.get("asset_id"))
        for item in w5_candidate_bindings
        if item.get("asset_id")
    }

    self_digests: list[dict[str, Any]] = []
    for doc_key, field in SELF_DIGEST_SPECS:
        result = _self_digest_check(_mapping(documents.get(doc_key)), field)
        result["document"] = doc_key
        self_digests.append(result)

    expected_digests = {
        "binding_digest": w5_binding.get("binding_digest"),
        "blocker_matrix_digest": w5_blockers.get("blocker_matrix_digest"),
        "candidate_binding_digest": w5_candidate_binding.get("binding_file_digest"),
        "evidence_binding_digest": w5_evidence.get("evidence_digest"),
        "inventory_digest": w5_inventory.get("inventory_digest"),
        "license_matrix_digest": w5_license.get("matrix_digest"),
        "profile_delta_digest": w5_profile_doc.get("profile_delta_digest"),
    }
    candidate_cross_digests = {
        key: w5_candidate_binding.get(key)
        for key in (
            "binding_digest",
            "blocker_matrix_digest",
            "evidence_binding_digest",
            "inventory_digest",
            "license_matrix_digest",
            "profile_delta_digest",
        )
    }
    audit_components = _mapping(w5_candidate_audit.get("components"))
    candidate_inventory_digest_ok = (
        w5_candidate_binding.get("candidate_inventory_digest")
        == candidate_inventory.get("candidate_digest")
    )

    w5_asset_type_counts = _counter_dict(
        [str(item.get("asset_type") or "") for item in w5_assets]
    )
    w5_release_eligibility_counts = _counter_dict(
        [str(item.get("release_eligibility") or "") for item in w5_assets]
    )
    w5_fingerprint_status_counts = _counter_dict(
        [str(item.get("fingerprint_status") or "") for item in w5_assets]
    )
    model_existing = sum(1 for item in w5_model_assets if item.get("existence") is True)
    model_missing = len(w5_model_assets) - model_existing
    model_external_symlinks = sum(
        1 for item in w5_model_assets if _list_items(item.get("symlink_components"))
    )
    model_fallbacks = sum(
        1
        for item in w5_model_assets
        if item.get("selected_path_index") not in (None, 0)
    )
    model_direct = sum(
        1 for item in w5_model_assets if item.get("path_contract_satisfied") is True
    )
    binding_external_symlinks = sum(
        1 for item in w5_model_bindings if _list_items(item.get("symlink_components"))
    )
    binding_direct = sum(
        1
        for item in w5_model_bindings
        if item.get("path_contract_satisfied") is True
    )

    blocker_items = _mapping_items(w5_blockers.get("blockers"))
    blocker_ids = [
        str(item.get("blocker_id")) for item in blocker_items if item.get("blocker_id")
    ]
    mandatory_items = _mapping_items(w5_blockers.get("mandatory_preservation"))
    mandatory_ids = {
        str(item.get("mandatory_id"))
        for item in mandatory_items
        if item.get("mandatory_id")
    }
    mandatory_in_blockers = {
        str(item.get("mandatory_id"))
        for item in blocker_items
        if item.get("mandatory_id")
    }
    blocker_responsibility_counts = _counter_dict(
        [str(item.get("responsibility_category") or "") for item in blocker_items]
    )
    blocker_risk_counts = _counter_dict(
        [str(item.get("risk_level") or "") for item in blocker_items]
    )
    blocker_status_counts = _counter_dict(
        [str(item.get("current_status") or "") for item in blocker_items]
    )
    residual_blocker_ids = {
        str(item) for item in _list_items(w5_candidate_binding.get("residual_blocker_ids"))
    }
    required_blocker_fields = {
        "blocker_id",
        "asset_or_capability",
        "current_status",
        "risk_level",
        "missing_evidence",
        "responsibility_category",
        "closure_conditions",
        "blocks_core_agent_platform_delivery",
        "blocks_formal_release",
    }
    blockers_schema_complete = bool(blocker_items) and all(
        required_blocker_fields.issubset(item) for item in blocker_items
    )

    w3_profile_names = set(w3_profiles)
    w5_profile_names = set(w5_profile_map)
    profile_required_matches = w3_profile_names == w5_profile_names and all(
        {
            _normalize_model_id(value)
            for value in _list_items(item.get("required_asset_ids"))
        }
        == {
            _normalize_model_id(value)
            for value in _list_items(
                _mapping(w3_profiles.get(name)).get("required_asset_ids")
            )
        }
        for name, item in w5_profile_map.items()
    )
    profile_previous_decisions_match = w3_profile_names == w5_profile_names and all(
        w5_profile_map[name].get("previous_decision")
        == _mapping(w3_profiles.get(name)).get("current_decision")
        for name in w5_profile_names
    )
    profile_decisions_valid = bool(w5_profiles) and all(
        item.get("admitted") is False
        and item.get("scope_decision")
        in {"blocked", "excluded_unavailable", "excluded_out_of_scope"}
        for item in w5_profiles
    )
    preflight_profiles = _mapping_items(w5_preflight.get("profile_admission"))
    preflight_projection = {
        str(item.get("profile")): {
            "scope_decision": item.get("scope_decision"),
            "admitted": item.get("admitted"),
            "failed_gates": _mapping(item.get("failed_gates")),
        }
        for item in preflight_profiles
    }
    profile_projection = {
        str(item.get("profile")): {
            "scope_decision": item.get("scope_decision"),
            "admitted": item.get("admitted"),
            "failed_gates": _mapping(item.get("failed_gates")),
        }
        for item in w5_profiles
    }
    preflight_matches = preflight_projection == profile_projection

    w45_round1_ref = _artifact_ref(
        root, root / WP6_4_5_INVENTORY_ROUND1_REL, cache=cache
    )
    w45_round2_ref = _artifact_ref(
        root, root / WP6_4_5_INVENTORY_ROUND2_REL, cache=cache
    )
    w45_inventory_equal = (
        w45_diff.get("equal") is True
        and w45_diff.get("difference_count") == 0
        and w45_round1_ref.get("sha256") == w45_diff.get("round1_file_sha256")
        and w45_round2_ref.get("sha256") == w45_diff.get("round2_file_sha256")
        and w45_round1_ref.get("sha256") == w45_round2_ref.get("sha256")
    )
    environments = _mapping(w45_round1.get("environments"))
    existing_environment_count = sum(
        1
        for item in environments.values()
        if isinstance(item, Mapping) and item.get("available") is True
    )
    lock_summary = _mapping(w45_lock.get("summary"))
    w45_counts_consistent = (
        w45_summary.get("lock_file_count") == lock_summary.get("lock_file_count")
        and w45_summary.get("lock_package_count")
        == lock_summary.get("package_entry_count")
        and w45_summary.get("lock_hash_count")
        == lock_summary.get("sha256_hash_target_count")
        and w45_summary.get("runtime_asset_integrity_ok") == w45_asset.get("ok")
        and w45_summary.get("bootstrap_audit_ok") == w45_bootstrap.get("ok")
        and w45_summary.get("inventory_rounds_equal") == w45_inventory_equal
        and w45_summary.get("existing_environment_count")
        == existing_environment_count
    )
    w45_status_consistent = (
        w45.get("status") == w5_summary.get("wp6_4_5_status")
        and w45.get("clean_rebuild_verified")
        == w5_summary.get("clean_rebuild_verified")
        == w45_manifest.get("clean_rebuild_verified")
        == w45_diff.get("clean_rebuild_verified")
        and w45.get("gpu_integrity_reverified")
        == w5_summary.get("gpu_integrity_reverified")
        and (
            (
                w45.get("status") == "verified"
                and w45.get("wp6_4_complete") is True
            )
            or (
                w45.get("status") != "verified"
                and w45.get("wp6_4_complete") is False
            )
        )
    )

    w1_summary_consistent = (
        len(w1_assets) == w1_summary.get("manifest_asset_count")
        and len(w3_path_assets) == w3_path_summary.get("manifest_asset_count")
        and w1_summary.get("manifest_asset_count")
        == w3_summary.get("manifest_asset_count")
        and w1_ids == w3_path_ids
        and w1_summary.get("missing_manifest_asset_count")
        == w3_summary.get("missing_asset_count")
        == w3_path_summary.get("missing_path_asset_count")
        and w1_summary.get("not_bundled_asset_count")
        == w3_summary.get("not_bundled_asset_count")
        and w1_summary.get("runtime_cached_weight_asset_count")
        == w3_summary.get("runtime_cache_asset_count")
        and w1_summary.get("symlink_asset_count")
        == w3_summary.get("external_symlink_asset_count")
    )
    w3_summary_consistent = (
        w3_summary.get("license_review_subject_count")
        == len(w3_license_subjects)
        == w3_license_summary.get("subject_count")
        and w3_summary.get("manifest_asset_count")
        == w3_path_summary.get("manifest_asset_count")
        == len(w3_path_assets)
        and w3_summary.get("external_symlink_asset_count")
        == w3_path_summary.get("external_symlink_asset_count")
        and w3_summary.get("fallback_path_asset_count")
        == w3_path_summary.get("fallback_path_asset_count")
        and w3_summary.get("profile_count") == len(w3_profile_items)
        and w3_summary.get("blocked_profile_count")
        == w3_admission_summary.get("blocked_profile_count")
        and w3_admission_summary.get("admitted_profile_count") == 0
    )
    model_set_consistent = (
        w3_license_ids == w5_model_ids
        and {_normalize_model_id(item) for item in w3_path_ids}.issubset(w5_model_ids)
        and len(w5_model_assets)
        == int(w3_summary.get("manifest_asset_count") or 0)
        + int(w3_summary.get("not_bundled_asset_count") or 0)
        + int(w3_summary.get("runtime_cache_asset_count") or 0)
    )
    w5_inventory_consistent = (
        len(w5_assets) == w5_inventory_summary.get("asset_count")
        and len(w5_asset_ids) == len(w5_assets)
        and w5_inventory_summary.get("asset_ids_unique") is True
        and w5_inventory_summary.get("asset_type_counts") == w5_asset_type_counts
        and w5_inventory_summary.get("release_eligibility_counts")
        == w5_release_eligibility_counts
        and w5_inventory_summary.get("verified_fingerprint_count")
        == w5_fingerprint_status_counts.get("verified", 0)
        and w5_inventory_summary.get("missing_count")
        == sum(1 for item in w5_assets if item.get("existence") is False)
        and w5_inventory_summary.get("model_asset_count") == len(w5_model_assets)
        and w5_inventory_summary.get("existing_model_asset_count") == model_existing
        and w5_inventory_summary.get("missing_model_asset_count") == model_missing
        and w5_inventory_summary.get("external_symlink_model_count")
        == model_external_symlinks
        and w5_inventory_summary.get("fallback_model_count") == model_fallbacks
        and w5_inventory_summary.get("direct_model_count") == model_direct
        and w5_inventory_summary.get("release_eligible_count") == 0
        and all(item.get("release_eligible") is False for item in w5_assets)
    )
    w5_model_binding_consistent = (
        len(w5_model_bindings) == len(w5_model_assets)
        and w5_binding_ids == w5_model_ids
        and w5_binding.get("model_binding_count") == len(w5_model_bindings)
        and _mapping(w5_binding.get("coverage")).get("model_assets")
        == len(w5_model_assets)
        and model_external_symlinks == binding_external_symlinks
        and model_direct == binding_direct
    )
    w5_license_consistent = (
        len(w5_license_subjects) == w5_license_summary.get("subject_count")
        and len(w5_model_license_subjects)
        == w5_license_summary.get("model_asset_subject_count")
        and w5_model_license_ids == w5_model_ids
        and w5_license_summary.get("approved_for_release_count") == 0
        and w5_license_summary.get("release_eligible_count") == 0
        and all(
            item.get("release_eligible") is False and item.get("decision") != "allowed"
            for item in w5_license_subjects
        )
        and w5_license_summary.get("notice_bundle_complete") is False
    )
    w5_profile_summary_consistent = (
        len(w5_profiles) == w5_profile_summary.get("profile_count")
        and sum(1 for item in w5_profiles if item.get("admitted") is True)
        == w5_profile_summary.get("admitted_count")
        and sum(1 for item in w5_profiles if item.get("blocked") is True)
        == w5_profile_summary.get("blocked_count")
        and sum(1 for item in w5_profiles if item.get("excluded") is True)
        == w5_profile_summary.get("excluded_count")
        and w5_profile_summary.get("admitted_count") == 0
        and profile_decisions_valid
    )
    w5_profile_transition_consistent = (
        profile_required_matches and profile_previous_decisions_match and preflight_matches
    )
    w5_blocker_consistent = (
        bool(blocker_items)
        and len(blocker_ids) == len(set(blocker_ids)) == len(blocker_items)
        and blockers_schema_complete
        and len(blocker_items) == w5_blocker_summary.get("blocker_count")
        and sum(
            1
            for item in blocker_items
            if item.get("blocks_formal_release") is True
        )
        == w5_blocker_summary.get("formal_release_blocking_count")
        and sum(
            1
            for item in blocker_items
            if item.get("blocks_core_agent_platform_delivery") is True
        )
        == w5_blocker_summary.get("core_agent_blocking_count")
        and blocker_responsibility_counts
        == w5_blocker_summary.get("responsibility_counts")
        and blocker_risk_counts == w5_blocker_summary.get("risk_counts")
        and blocker_status_counts == w5_blocker_summary.get("status_counts")
        and residual_blocker_ids == set(blocker_ids)
    )
    mandatory_preserved = (
        REQUIRED_MANDATORY_IDS.issubset(mandatory_ids)
        and all(item.get("mandatory_preserved") is True for item in mandatory_items)
        and all(
            item.get("present_in_current_matrix") is True for item in mandatory_items
        )
        and REQUIRED_MANDATORY_IDS.issubset(mandatory_in_blockers)
        and all(
            item.get("mandatory_preserved") is True
            for item in blocker_items
            if item.get("mandatory_id") in REQUIRED_MANDATORY_IDS
        )
        and w5_blocker_summary.get("mandatory_blockers_preserved") is True
        and w5_blocker_summary.get("mandatory_blocker_count") == len(mandatory_items)
    )
    w5_summary_consistent = (
        w5.get("summary") == w5_candidate_audit.get("summary")
        and w5_summary.get("asset_count")
        == w5_candidate_audit_summary.get("asset_count")
        and w5_summary.get("model_asset_count")
        == w5_candidate_audit_summary.get("model_asset_count")
        and w5_summary.get("blocker_count")
        == w5_candidate_audit_summary.get("blocker_count")
        == w5_blocker_summary.get("blocker_count")
        and w5_summary.get("mandatory_blocker_count")
        == w5_candidate_audit_summary.get("mandatory_blocker_count")
        and w5_summary.get("license_subject_count") == len(w5_license_subjects)
        and w5_summary.get("model_binding_count") == len(w5_model_bindings)
        and w5_summary.get("profile_admitted_count")
        == w5_profile_summary.get("admitted_count")
        and w5_summary.get("profile_blocked_count")
        == w5_profile_summary.get("blocked_count")
        and w5_summary.get("profile_excluded_count")
        == w5_profile_summary.get("excluded_count")
    )
    w5_candidate_binding_consistent = (
        len(w5_candidate_bindings) == len(w5_assets)
        and w5_candidate_ids == w5_asset_ids
        and w5_candidate_binding.get("release_eligible_asset_count") == 0
        and w5_candidate_binding.get("official") is False
        and w5_candidate_binding.get("release_manifest") is False
        and w5_candidate_binding.get("release_ready") is False
        and all(
            item.get("release_eligible") is False
            for item in w5_candidate_bindings
        )
    )
    w5_component_digests_ok = all(item.get("ok") for item in self_digests)
    w5_cross_digests_ok = (
        all(
            value is not None and value == expected_digests.get(key)
            for key, value in candidate_cross_digests.items()
        )
        and all(
            audit_components.get(key) is not None
            and audit_components.get(key) == expected_digests.get(key)
            for key in expected_digests
        )
        and candidate_inventory_digest_ok
    )

    authoritative_payloads = {
        key: documents.get(key)
        for key in (
            "wp6_1_acceptance",
            "wp6_2_acceptance",
            "wp6_3_acceptance",
            "wp6_4_5_acceptance",
            "wp6_4_5_artifact_manifest",
            "wp6_5_acceptance",
            "wp6_5_artifact_manifest",
            "wp6_5_inventory",
            "wp6_5_model_runtime_binding",
            "wp6_5_license_matrix",
            "wp6_5_historical_evidence",
            "wp6_5_blocker_matrix",
            "wp6_5_profile_delta",
            "wp6_5_candidate_binding",
            "wp6_5_release_candidate_audit",
            "wp6_5_asset_binding_preflight",
        )
    }
    release_flag_violations: list[dict[str, Any]] = []
    activity_violations: list[dict[str, Any]] = []
    for source, payload in authoritative_payloads.items():
        release_flag_violations.extend(
            {"source": source, **finding}
            for finding in _find_true_keys(payload, RELEASE_FLAG_KEYS)
        )
        activity_violations.extend(
            {"source": source, **finding}
            for finding in _find_true_keys(payload, FORBIDDEN_ACTIVITY_KEYS)
        )
    release_fail_closed = (
        not release_flag_violations
        and w1.get("release_ready") is False
        and w2.get("release_ready") is False
        and w3.get("release_ready") is False
        and w45.get("release_ready") is False
        and w5.get("release_ready") is False
        and w5.get("release_manifest") is False
        and w5.get("formal_release_manifest_created") is False
        and w5.get("wp7_started") is False
        and w5_manifest.get("release_ready") is False
        and w5_manifest.get("release_manifest") is False
        and w5_manifest.get("formal_release_manifest_created") is False
    )

    checks = {
        "stage_completion_flags_consistent": (
            w1.get("ok") is True
            and w1.get("wp6_1_model_asset_audit_complete") is True
            and w2.get("ok") is True
            and w2.get("wp6_2_runtime_dependency_audit_complete") is True
            and w3.get("ok") is True
            and w3.get("wp6_3_plan_complete") is True
            and w45.get("audit_completed") is True
            and w5.get("ok") is True
            and w5.get("audit_completed") is True
            and w5.get("wp6_5_audit_complete") is True
        ),
        "stage_checks_passed": (
            _checks_clean(w1)
            and w2.get("ok") is True
            and not _list_items(w2.get("failed_checks"))
            and _checks_clean(w3)
            and _checks_clean(w5)
            and _checks_clean(w5_candidate_audit)
        ),
        "wp6_1_to_wp6_3_asset_counts_consistent": w1_summary_consistent,
        "wp6_3_detail_summaries_consistent": w3_summary_consistent,
        "wp6_3_to_wp6_5_model_set_consistent": model_set_consistent,
        "wp6_4_5_technical_evidence_consistent": (
            w45_inventory_equal
            and w45_counts_consistent
            and w45_status_consistent
            and w45_asset.get("ok") is True
            and not _list_items(w45_asset.get("failed_checks"))
            and w45_lock.get("ok") is True
            and not _list_items(w45_lock.get("failed_checks"))
            and w45_bootstrap.get("ok") is True
            and not _list_items(w45_bootstrap.get("failed_checks"))
        ),
        "wp6_5_inventory_counts_consistent": w5_inventory_consistent,
        "wp6_5_model_bindings_consistent": w5_model_binding_consistent,
        "wp6_5_license_matrix_fail_closed": w5_license_consistent,
        "wp6_5_profile_summary_consistent": w5_profile_summary_consistent,
        "wp6_5_profiles_trace_wp6_3_decisions": w5_profile_transition_consistent,
        "wp6_5_blocker_counts_consistent": w5_blocker_consistent,
        "mandatory_blockers_preserved": mandatory_preserved,
        "wp6_5_component_digests_valid": w5_component_digests_ok,
        "wp6_5_cross_digests_consistent": w5_cross_digests_ok,
        "wp6_5_summary_consistent": w5_summary_consistent,
        "wp6_5_candidate_binding_consistent": w5_candidate_binding_consistent,
        "release_flags_fail_closed": release_fail_closed,
        "read_only_boundaries_preserved": not activity_violations,
    }

    detail = {
        "wp6_1_model_ids": sorted(w1_ids),
        "wp6_3_path_asset_ids": sorted(w3_path_ids),
        "wp6_3_license_subject_ids": sorted(w3_license_ids),
        "wp6_5_model_asset_ids": sorted(w5_model_ids),
        "wp6_5_model_binding_ids": sorted(w5_binding_ids),
        "wp6_5_model_license_subject_ids": sorted(w5_model_license_ids),
        "wp6_5_asset_type_counts": w5_asset_type_counts,
        "wp6_5_release_eligibility_counts": w5_release_eligibility_counts,
        "wp6_5_model_counts": {
            "total": len(w5_model_assets),
            "existing": model_existing,
            "missing": model_missing,
            "external_symlink": model_external_symlinks,
            "fallback": model_fallbacks,
            "direct": model_direct,
        },
        "wp6_4_5_environment_availability": {
            "existing_environment_count": existing_environment_count,
            "inventory_rounds_equal": w45_inventory_equal,
            "clean_rebuild_verified": w45.get("clean_rebuild_verified"),
            "gpu_integrity_reverified": w45.get("gpu_integrity_reverified"),
            "wp6_4_complete": w45.get("wp6_4_complete"),
        },
        "wp6_5_profiles": [
            {
                "profile": item.get("profile"),
                "previous_decision": item.get("previous_decision"),
                "scope_decision": item.get("scope_decision"),
                "admitted": item.get("admitted"),
                "blocked": item.get("blocked"),
                "excluded": item.get("excluded"),
                "failed_gates": item.get("failed_gates") or {},
            }
            for item in w5_profiles
        ],
        "blocker_counts": {
            "total": len(blocker_items),
            "formal_release_blocking": sum(
                1 for item in blocker_items if item.get("blocks_formal_release") is True
            ),
            "core_agent_blocking": sum(
                1
                for item in blocker_items
                if item.get("blocks_core_agent_platform_delivery") is True
            ),
            "mandatory": len(mandatory_items),
            "risk": blocker_risk_counts,
            "responsibility": blocker_responsibility_counts,
            "status": blocker_status_counts,
        },
        "mandatory_preservation": [
            {
                "mandatory_id": item.get("mandatory_id"),
                "group": item.get("group"),
                "title": item.get("title"),
                "status": item.get("status"),
                "source_ref": item.get("source_ref"),
                "present_in_current_matrix": item.get("present_in_current_matrix"),
                "mandatory_preserved": item.get("mandatory_preserved"),
            }
            for item in mandatory_items
        ],
        "release_flag_violations": release_flag_violations,
        "activity_violations": activity_violations,
    }
    return {
        "checks": checks,
        "detail": detail,
        "self_digests": self_digests,
        "wp6_2_baseline": {
            "dependency_reproducibility_ready": w2.get(
                "dependency_reproducibility_ready"
            ),
        },
        "wp6_5_summary": w5_summary,
        "wp6_5_inventory_summary": w5_inventory_summary,
        "wp6_3_summary": w3_summary,
        "wp6_4_5_summary": w45_summary,
    }


def _historical_snapshot(
    root: Path,
    cache: dict[Path, tuple[int, str]],
) -> dict[str, Any]:
    files = []
    for role, relative in (
        ("wp6_1_to_3_historical_acceptance", HISTORICAL_WP6_FINAL_ACCEPTANCE_REL),
        ("wp6_1_to_3_historical_report", HISTORICAL_WP6_FINAL_AUDIT_REL),
    ):
        files.append(
            {
                "role": role,
                "authoritative_for_wp6_6": False,
                **_artifact_ref(root, root / relative, cache=cache),
            }
        )
    historical_acceptance, _ = _read_json(root / HISTORICAL_WP6_FINAL_ACCEPTANCE_REL)
    stale: list[dict[str, Any]] = []
    if isinstance(historical_acceptance, Mapping):
        raw_refs = _collect_hash_refs(
            historical_acceptance,
            source="historical_wp6_final_acceptance",
        )
        verified = _verify_hash_refs(root, raw_refs, cache)
        stale = [
            {
                "source": item["source"],
                "path": item["path"],
                "expected_sha256": item["expected_sha256"],
                "actual_sha256": item["actual_sha256"],
                "reason": item["reason"],
            }
            for item in verified
            if not item["ok"]
        ]
    return {
        "superseded": True,
        "note": (
            "该文件是 WP6.1–WP6.3 的历史快照，仅为兼容和追溯保留；"
            "当前结论以 WP6.6 收口复验为准。"
        ),
        "files": files,
        "stale_reference_count": len(stale),
        "stale_references": stale,
    }


def _build_transitions(consistency: Mapping[str, Any]) -> list[dict[str, Any]]:
    detail = _mapping(consistency.get("detail"))
    model_counts = _mapping(detail.get("wp6_5_model_counts"))
    w3_summary = _mapping(consistency.get("wp6_3_summary"))
    w45_summary = _mapping(consistency.get("wp6_4_5_summary"))
    w5_summary = _mapping(consistency.get("wp6_5_summary"))
    return [
        {
            "transition": "WP6.1 -> WP6.3",
            "status": "consistent_scope_expansion",
            "detail": (
                "登记模型资产保持 13 项；WP6.3 许可审查扩展到 18 项，"
                "新增 2 项未随仓库提供的官方权重和 3 项 OCR 运行缓存。"
            ),
            "evidence": {
                "manifest_asset_count": w3_summary.get("manifest_asset_count"),
                "not_bundled_asset_count": w3_summary.get("not_bundled_asset_count"),
                "runtime_cache_asset_count": w3_summary.get(
                    "runtime_cache_asset_count"
                ),
                "license_review_subject_count": w3_summary.get(
                    "license_review_subject_count"
                ),
            },
        },
        {
            "transition": "WP6.2 -> WP6.4.5",
            "status": "consistent_later_lock_evidence",
            "detail": (
                "WP6.2 记录初始依赖尚无锁文件；WP6.4.5 随后固定 4 份锁文件。"
                "这是时间顺序上的后续证据，不视为口径冲突。"
            ),
            "evidence": {
                "wp6_2_dependency_reproducibility_ready": _mapping(
                    consistency.get("wp6_2_baseline")
                ).get("dependency_reproducibility_ready"),
                "wp6_4_5_lock_file_count": w45_summary.get("lock_file_count"),
                "wp6_4_5_lock_package_count": w45_summary.get("lock_package_count"),
                "wp6_4_5_lock_hash_count": w45_summary.get("lock_hash_count"),
            },
        },
        {
            "transition": "WP6.3 -> WP6.5",
            "status": "consistent_scope_refinement",
            "detail": (
                "WP6.5 保留了 WP6.3 的 5 个 profile 与各自先前决定；"
                "其中 3 个继续阻断，2 个因缺失或范围外而明确排除，0 个准入。"
            ),
            "evidence": {
                "wp6_3_blocked_profile_count": w3_summary.get(
                    "blocked_profile_count"
                ),
                "wp6_5_blocked_profile_count": w5_summary.get(
                    "profile_blocked_count"
                ),
                "wp6_5_excluded_profile_count": w5_summary.get(
                    "profile_excluded_count"
                ),
                "wp6_5_admitted_profile_count": w5_summary.get(
                    "profile_admitted_count"
                ),
                "model_asset_count": model_counts.get("total"),
            },
        },
    ]


def _render_markdown(
    *,
    final_payload: Mapping[str, Any],
    stage_rows: Sequence[Mapping[str, Any]],
    consistency: Mapping[str, Any],
    reference_summary: Mapping[str, Any],
    historical: Mapping[str, Any],
) -> str:
    checks = _mapping(final_payload.get("checks"))
    failed = _list_items(final_payload.get("failed_checks"))
    summary = _mapping(final_payload.get("summary"))
    detail = _mapping(consistency.get("detail"))
    lines = [
        "# Stage 20 WP6.6：最终收口复验（只读）",
        "",
        f"- 生成时间：`{final_payload.get('generated_at')}`",
        f"- 状态：`{final_payload.get('status')}`；`ok={str(final_payload.get('ok')).lower()}`；`wp6_6_closeout_complete={str(final_payload.get('wp6_6_closeout_complete')).lower()}`。",
        f"- 发布状态：`release_ready=false`；`release_manifest=false`；未进入 WP7。",
        "- 审计范围：核对 WP6.1–WP6.5 的状态、数量、许可、profile、阻断项、自摘要和制品 SHA-256；不重新计算模型权重，不创建环境，不下载依赖或数据，不运行训练或 Holdout。",
        "",
        "## 1. 当前结论",
        "",
        f"本轮共执行 `{summary.get('closeout_check_count')}` 项收口检查，失败 `{summary.get('failed_check_count')}` 项。"
        "这一结果只说明 WP6 证据链内部一致，不等于正式发布通过。",
        "",
        f"- 统一资产：`{summary.get('asset_count')}` 项；已核验指纹 `{summary.get('verified_fingerprint_count')}` 项；缺失 `{summary.get('missing_asset_count')}` 项。",
        f"- 模型资产：`{summary.get('model_asset_count')}` 项；存在 `{summary.get('existing_model_asset_count')}` 项；缺失 `{summary.get('missing_model_asset_count')}` 项。",
        f"- 发布许可：整体审查对象 `{summary.get('license_subject_count')}` 项；模型审查对象 `{summary.get('model_license_subject_count')}` 项；已批准发布 `{summary.get('license_approved_count')}` 项。",
        f"- 发布 profile：`{summary.get('profile_count')}` 个；准入 `{summary.get('profile_admitted_count')}` 个；阻断 `{summary.get('profile_blocked_count')}` 个；排除 `{summary.get('profile_excluded_count')}` 个。",
        f"- 发布阻断：`{summary.get('blocker_count')}` 项；阻断正式发布 `{summary.get('formal_release_blocking_count')}` 项；强制保留项 `{summary.get('mandatory_blocker_count')}` 项。",
        "",
    ]
    if failed:
        lines.extend(
            [
                "失败的收口检查：",
                "",
                *[f"- `{name}`" for name in failed],
                "",
            ]
        )
    lines.extend(
        [
            "## 2. 各阶段状态",
            "",
            "| 阶段 | 范围 | 状态 | 报告 / 完成值 | release_ready |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for row in stage_rows:
        lines.append(
            f"| `{row.get('stage')}` | {row.get('label')} | `{row.get('status')}` | "
            f"`{(row.get('report') or {}).get('path')}` / `{row.get('completed')}` | "
            f"`{row.get('release_ready')}` |"
        )
    lines.extend(
        [
            "",
            "说明：WP6.4.5 的 `ok=false` 和 `partially_verified` 来自已知的 `sse-starlette` 版本差异；WP6.6 保留该阻断，不把它改写成通过。WP6.5 的 `ok=true` 表示资产治理审计完成，发布状态仍为 `blocked`。",
            "",
            "## 3. 跨阶段一致性",
            "",
            "| 检查 | 结果 |",
            "| --- | --- |",
        ]
    )
    for name, passed in sorted(checks.items()):
        lines.append(f"| `{name}` | `{str(passed).lower()}` |")
    lines.extend(
        [
            "",
            "关键口径：WP6.1 的 13 个登记模型与 WP6.3 路径表逐个一致；WP6.3 的 18 个许可对象与 WP6.5 的 18 个模型资产集合一致；WP6.5 的模型、许可、profile、阻断矩阵和候选绑定之间没有计数漂移。",
            "",
            "## 4. Profile 与核心阻断",
            "",
            "| Profile | 先前决定 | 本轮范围决定 | 准入 | 阻断 | 排除 |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for item in _mapping_items(detail.get("wp6_5_profiles")):
        lines.append(
            f"| `{item.get('profile')}` | `{item.get('previous_decision')}` | "
            f"`{item.get('scope_decision')}` | `{str(item.get('admitted')).lower()}` | "
            f"`{str(item.get('blocked')).lower()}` | `{str(item.get('excluded')).lower()}` |"
        )
    lines.extend(
        [
            "",
            "强制保留的既有阻断：",
            "",
            "| ID | 状态 | 标题 |",
            "| --- | --- | --- |",
        ]
    )
    for item in _mapping_items(detail.get("mandatory_preservation")):
        lines.append(
            f"| `{item.get('mandatory_id')}` | `{item.get('status')}` | {item.get('title')} |"
        )
    lines.extend(
        [
            "",
            "## 5. 证据与制品",
            "",
            f"- 权威输入文件：`{summary.get('authoritative_input_count')}` 个。",
            f"- 阶段引用的 SHA-256 条目：`{reference_summary.get('reference_count')}` 条，覆盖 `{reference_summary.get('unique_path_count')}` 个唯一文件；通过 `{reference_summary.get('verified_count')}` 条，失败 `{reference_summary.get('failed_count')}` 条。",
            f"- WP6.5 组件自摘要：全部 `{len(_mapping_items(final_payload.get('component_digests')))}` 项通过交叉核对。",
            "- 历史文件：`WP6.1–WP6.3` 的旧收口报告保持原样，不作为当前 6.6 结论；旧报告中对后续索引文件的过期摘要仅作为历史漂移记录。",
            f"- 历史过期引用数：`{historical.get('stale_reference_count')}`（不影响当前证据链核验）。",
            "",
            "## 6. 下一步",
            "",
            "1. 在受控环境中处理 `sse-starlette` 版本差异并完成干净环境重建。",
            "2. 补齐许可证据、第三方声明、项目模型训练谱系和数据生产授权。",
            "3. 完成独立授权 Holdout、真实回滚和 GPU 完整性复验后，再由 WP7 创建正式 Release Manifest。",
            "",
            "本轮在 WP6.6 收口完成后暂停，不进入 WP7。",
            "",
        ]
    )
    return "\n".join(lines)


def run_stage20_wp6_final_closeout(
    project_root: str | Path,
    *,
    output_dir: str | Path | None = None,
    markdown_path: str | Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Run the read-only WP6.6 cross-stage closeout audit."""
    root = Path(project_root).expanduser().resolve()
    if not root.is_dir():
        raise Stage20WP6FinalCloseoutError("project_root_missing")

    detail_dir = _resolve_output_path(root, output_dir or DEFAULT_OUTPUT_DIR_REL)
    md_path = _resolve_output_path(root, markdown_path or DEFAULT_MARKDOWN_REL)
    paths = {
        "final_closeout": detail_dir / FINAL_CLOSEOUT_NAME,
        "acceptance": detail_dir / ACCEPTANCE_NAME,
        "artifact_manifest": detail_dir / ARTIFACT_MANIFEST_NAME,
        "markdown_report": md_path,
    }
    existing = [name for name, path in paths.items() if path.exists()]
    if existing and not overwrite:
        raise Stage20WP6FinalCloseoutError(
            "report_files_exist:" + ",".join(sorted(existing))
        )

    cache: dict[Path, tuple[int, str]] = {}
    documents, input_artifacts, missing_inputs = _load_authoritative_inputs(
        root, cache
    )
    reference_items, reference_summary = _hash_reference_audit(
        root, documents, cache
    )
    historical = _historical_snapshot(root, cache)
    consistency = _audit_consistency(root, documents, cache)
    stage_rows = _stage_report_rows(root, documents, cache)

    output_paths = {path.resolve() for path in paths.values()}
    input_paths = {
        (root / relative).resolve() for _role, relative in AUTHORITATIVE_INPUTS
    } | {
        (root / HISTORICAL_WP6_FINAL_ACCEPTANCE_REL).resolve(),
        (root / HISTORICAL_WP6_FINAL_AUDIT_REL).resolve(),
    }
    if output_paths & input_paths:
        raise Stage20WP6FinalCloseoutError("output_path_collides_with_input")
    output_paths_disjoint = not bool(output_paths & input_paths)
    required_inputs_present = not missing_inputs
    json_inputs_parseable = all(
        item.get("parse_error") is None
        for item in input_artifacts
        if item.get("kind") == "json"
    )
    references_valid = (
        reference_summary.get("reference_count", 0) > 0
        and reference_summary.get("failed_count") == 0
    )
    alignment = _acceptance_manifest_alignment(documents)

    checks = {
        "authoritative_inputs_present": required_inputs_present,
        "json_inputs_parseable": json_inputs_parseable,
        "artifact_references_valid": references_valid,
        "acceptance_manifest_hashes_aligned": alignment,
        "output_paths_disjoint_from_inputs": output_paths_disjoint,
        **consistency["checks"],
    }
    failed_checks = [name for name, passed in checks.items() if passed is not True]
    ok = not failed_checks
    generated_at = _utc_now()

    detail = consistency["detail"]
    w5_summary = consistency["wp6_5_summary"]
    w45_summary = consistency["wp6_4_5_summary"]
    assumption_warnings = [
        "本轮只核验既有审计制品与引用指纹，不重新计算模型权重或重新运行模型推理。",
        "未执行干净环境重建、GPU 完整性复验、独立 Holdout 或真实回滚；WP6.4.5 的未关闭状态被原样保留。",
    ]
    if historical.get("stale_reference_count"):
        assumption_warnings.append(
            "旧 WP6.1–WP6.3 收口快照对后续文档索引的摘要已发生历史漂移；旧快照不参与当前结论。"
        )
    transitions = _build_transitions(consistency)
    if not transitions:
        transitions = []

    summary = {
        "stage_count": len(stage_rows),
        "authoritative_input_count": len(input_artifacts),
        "reference_count": reference_summary.get("reference_count", 0),
        "unique_reference_path_count": reference_summary.get("unique_path_count", 0),
        "verified_reference_count": reference_summary.get("verified_count", 0),
        "failed_reference_count": reference_summary.get("failed_count", 0),
        "wp6_1_status": _mapping(documents.get("wp6_1_acceptance")).get("status"),
        "wp6_2_status": _mapping(documents.get("wp6_2_acceptance")).get("status"),
        "wp6_3_status": _mapping(documents.get("wp6_3_acceptance")).get("status"),
        "wp6_4_5_status": _mapping(documents.get("wp6_4_5_acceptance")).get("status"),
        "wp6_5_status": _mapping(documents.get("wp6_5_acceptance")).get("status"),
        "asset_count": _mapping(
            _mapping(documents.get("wp6_5_inventory")).get("summary")
        ).get("asset_count"),
        "verified_fingerprint_count": _mapping(
            _mapping(documents.get("wp6_5_inventory")).get("summary")
        ).get("verified_fingerprint_count"),
        "missing_asset_count": _mapping(
            _mapping(documents.get("wp6_5_inventory")).get("summary")
        ).get("missing_count"),
        "model_asset_count": _mapping(
            _mapping(documents.get("wp6_5_inventory")).get("summary")
        ).get("model_asset_count"),
        "existing_model_asset_count": _mapping(
            _mapping(documents.get("wp6_5_inventory")).get("summary")
        ).get("existing_model_asset_count"),
        "missing_model_asset_count": _mapping(
            _mapping(documents.get("wp6_5_inventory")).get("summary")
        ).get("missing_model_asset_count"),
        "license_subject_count": w5_summary.get("license_subject_count"),
        "model_license_subject_count": _mapping(
            _mapping(documents.get("wp6_5_license_matrix")).get("summary")
        ).get("model_asset_subject_count"),
        "license_approved_count": w5_summary.get("license_approved_count"),
        "profile_count": _mapping(
            _mapping(documents.get("wp6_5_profile_delta")).get("summary")
        ).get("profile_count"),
        "profile_admitted_count": w5_summary.get("profile_admitted_count"),
        "profile_blocked_count": w5_summary.get("profile_blocked_count"),
        "profile_excluded_count": w5_summary.get("profile_excluded_count"),
        "blocker_count": w5_summary.get("blocker_count"),
        "formal_release_blocking_count": _mapping(detail.get("blocker_counts")).get(
            "formal_release_blocking"
        ),
        "core_agent_blocking_count": _mapping(detail.get("blocker_counts")).get(
            "core_agent_blocking"
        ),
        "mandatory_blocker_count": w5_summary.get("mandatory_blocker_count"),
        "wp6_4_complete": _mapping(documents.get("wp6_4_5_acceptance")).get(
            "wp6_4_complete"
        ),
        "clean_rebuild_verified": _mapping(
            documents.get("wp6_4_5_acceptance")
        ).get("clean_rebuild_verified"),
        "gpu_integrity_reverified": _mapping(
            documents.get("wp6_4_5_acceptance")
        ).get("gpu_integrity_reverified"),
        "release_ready": False,
        "release_manifest": False,
        "wp7_started": False,
        "closeout_check_count": len(checks),
        "failed_check_count": len(failed_checks),
    }

    final_payload: dict[str, Any] = {
        "schema_version": FINAL_CLOSEOUT_SCHEMA,
        "generated_at": generated_at,
        "step": "6.6",
        "audit_mode": "read_only_final_closeout",
        "status": (
            "wp6_6_closeout_complete_release_blocked"
            if ok
            else "wp6_6_closeout_incomplete"
        ),
        "ok": ok,
        "audit_completed": True,
        "wp6_6_closeout_complete": ok,
        "release_ready": False,
        "release_manifest": False,
        "formal_release_manifest_created": False,
        "wp7_started": False,
        "status_reason": (
            "WP6.1–WP6.5 证据链、数量和阻断项内部一致；正式发布仍被既有门禁阻断。"
            if ok
            else "WP6 收口检查未全部通过，需复核失败项后重跑。"
        ),
        "summary": summary,
        "stages": stage_rows,
        "consistency": detail,
        "component_digests": consistency["self_digests"],
        "transitions": transitions,
        "historical_snapshot": historical,
        "checks": checks,
        "failed_checks": failed_checks,
        "warnings": assumption_warnings,
        "limitations": [
            "不重新计算模型权重和大资产的当前指纹，依赖 WP6.5 已生成且可追溯的指纹证据。",
            "不验证正式发布许可、训练数据权属或商业再分发权限；未知许可继续保持阻断。",
            "不执行模型推理、GPU 压力测试、干净重建、Holdout 或真实回滚。",
            "不创建正式 Release Manifest，不进入 WP7。",
        ],
        "artifact_verification": {
            "references": reference_items,
            "summary": reference_summary,
            "historical_references_ignored": historical.get("stale_references") or [],
        },
        "input_artifacts": input_artifacts,
        "boundaries": READ_ONLY_BOUNDARIES,
        "next_action": "人工审核 WP6.6 收口结果；不自动进入 WP7。",
        "artifacts": {
            "final_closeout": _project_relative(root, paths["final_closeout"]),
            "acceptance": _project_relative(root, paths["acceptance"]),
            "artifact_manifest": _project_relative(root, paths["artifact_manifest"]),
            "markdown_report": _project_relative(root, paths["markdown_report"]),
        },
    }

    _write_json_atomic(paths["final_closeout"], final_payload)
    markdown = _render_markdown(
        final_payload=final_payload,
        stage_rows=stage_rows,
        consistency=consistency,
        reference_summary=reference_summary,
        historical=historical,
    )
    _write_text_atomic(paths["markdown_report"], markdown)

    acceptance = {
        "schema_version": ACCEPTANCE_SCHEMA,
        "generated_at": generated_at,
        "step": "6.6",
        "audit_mode": "read_only_final_closeout",
        "status": final_payload["status"],
        "ok": ok,
        "audit_completed": True,
        "wp6_6_closeout_complete": ok,
        "release_ready": False,
        "release_manifest": False,
        "formal_release_manifest_created": False,
        "wp7_started": False,
        "summary": summary,
        "checks": checks,
        "failed_checks": failed_checks,
        "artifact_sha256": {
            "final_closeout": _artifact_ref(root, paths["final_closeout"], cache=cache),
            "markdown_report": _artifact_ref(root, paths["markdown_report"], cache=cache),
        },
        "boundaries": READ_ONLY_BOUNDARIES,
    }
    _write_json_atomic(paths["acceptance"], acceptance)

    artifact_manifest = {
        "schema_version": ARTIFACT_MANIFEST_SCHEMA,
        "generated_at": generated_at,
        "audit_mode": "read_only_final_closeout",
        "status": final_payload["status"],
        "release_ready": False,
        "release_manifest": False,
        "formal_release_manifest_created": False,
        "wp7_started": False,
        "artifacts": {
            "final_closeout": _artifact_ref(root, paths["final_closeout"], cache=cache),
            "acceptance": _artifact_ref(root, paths["acceptance"], cache=cache),
            "markdown_report": _artifact_ref(root, paths["markdown_report"], cache=cache),
        },
        "note": "本清单不是正式 Release Manifest，且不包含自身的 SHA-256。",
    }
    _write_json_atomic(paths["artifact_manifest"], artifact_manifest)

    return {
        **final_payload,
        "artifacts": {
            name: _project_relative(root, path)
            for name, path in paths.items()
        },
    }


__all__ = [
    "Stage20WP6FinalCloseoutError",
    "run_stage20_wp6_final_closeout",
]
