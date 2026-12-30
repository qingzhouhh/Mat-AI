"""Stage 20 WP8.0 release-closure baseline.

The existing Stage 20 plan ends at WP7.  WP8 therefore starts with a
controlled release-closure baseline: bind the WP7 decision and its artifact
digests, reconcile the remaining blockers, and define the evidence needed to
close them.  This module never creates a formal Release Manifest, changes a
blocker status, modifies runtime environments, or writes outside the requested
project root.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR_REL = Path("docs/release/stage20/wp8")
DEFAULT_WP7_DIR_REL = Path("docs/release/stage20/wp7")
DEFAULT_WP6_DIR_REL = Path("docs/release/stage20/wp6_model_dependencies")

WP7_ACCEPTANCE_NAME = "wp7_acceptance.json"
WP7_ARTIFACT_MANIFEST_NAME = "wp7_artifact_manifest.json"
WP7_CANDIDATE_MANIFEST_NAME = "wp7_release_candidate_manifest.json"
WP6_BLOCKER_MATRIX_NAME = "wp6_6_5_blocker_matrix.json"
WP6_ACCEPTANCE_NAME = "wp6_6_5_acceptance.json"
FORMAL_RELEASE_MANIFEST_REL = Path("data/release_manifest.json")

WP8_BASELINE_JSON_NAME = "wp8_baseline.json"
WP8_ACTION_PLAN_JSON_NAME = "wp8_blocker_action_plan.json"
WP8_FINAL_REPORT_NAME = "WP8.0_RELEASE_CLOSURE_BASELINE.md"
WP8_ARTIFACT_MANIFEST_NAME = "wp8_artifact_manifest.json"

WP7_ACCEPTANCE_SCHEMA = "mat-ai/stage20-wp7-acceptance/v1"
WP7_ARTIFACT_MANIFEST_SCHEMA = "mat-ai/stage20-wp7-artifact-manifest/v1"
WP8_BASELINE_SCHEMA = "mat-ai/stage20-wp8-baseline/v1"
WP8_ACTION_PLAN_SCHEMA = "mat-ai/stage20-wp8-blocker-action-plan/v1"
WP8_ARTIFACT_MANIFEST_SCHEMA = "mat-ai/stage20-wp8-artifact-manifest/v1"

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
WP8_BASELINE_STATUSES = {
    "baseline_verified_release_blocked",
    "invalid_source_state",
}
CLOSURE_WORKSTREAMS = {
    "controlled_engineering",
    "external_authorization",
    "external_scientific_validation",
    "formal_release_gate",
    "rollback_validation",
    "keep_deferred",
}


class Stage20WP8ReleaseClosureError(RuntimeError):
    """Raised when WP8 cannot safely establish or write its baseline."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _json_text(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_text_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    os.replace(temporary, path)


def _write_json_atomic(path: Path, payload: Any) -> None:
    _write_text_atomic(path, _json_text(payload))


def _safe_relative(value: str | Path) -> str | None:
    path = Path(str(value))
    if not str(path) or path.is_absolute() or ".." in path.parts:
        return None
    return path.as_posix()


def _resolve_project_path(root: Path, value: str | Path) -> Path:
    candidate = Path(value).expanduser()
    resolved = candidate.resolve() if candidate.is_absolute() else (root / candidate).resolve()
    try:
        resolved.relative_to(root.resolve())
    except ValueError as exc:
        raise Stage20WP8ReleaseClosureError("path_outside_project_root") from exc
    return resolved


def _resolve_directory(
    root: Path,
    value: str | Path | None,
    default_relative: Path,
) -> Path:
    selected = default_relative if value is None else value
    return _resolve_project_path(root, selected)


def _project_relative(root: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError as exc:
        raise Stage20WP8ReleaseClosureError("path_outside_project_root") from exc


def _read_json(path: Path) -> Any:
    if not path.is_file():
        raise Stage20WP8ReleaseClosureError(f"source_file_missing:{path.name}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise Stage20WP8ReleaseClosureError(
            f"source_json_invalid:{path.name}:{type(exc).__name__}"
        ) from exc


def _source_ref(root: Path, path: Path) -> dict[str, Any]:
    relative = _project_relative(root, path)
    exists = path.is_file()
    return {
        "path": relative,
        "exists": exists,
        "bytes": int(path.stat().st_size) if exists else None,
        "sha256": _sha256_file(path) if exists else None,
    }


def validate_wp7_artifact_manifest(
    root: Path,
    *,
    manifest: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate every WP7 artifact file and digest listed in its manifest."""

    errors: list[str] = []
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        errors.append("artifacts_missing")
        artifacts = []
    if manifest.get("schema_version") != WP7_ARTIFACT_MANIFEST_SCHEMA:
        errors.append("schema_version_invalid")
    if manifest.get("artifact_count") != len(artifacts):
        errors.append("artifact_count_mismatch")
    if manifest.get("all_artifacts_present") is not True:
        errors.append("all_artifacts_present_not_true")
    if manifest.get("missing_count") != 0:
        errors.append("missing_count_not_zero")

    verified: list[dict[str, Any]] = []
    seen_paths: set[str] = set()
    for index, artifact in enumerate(artifacts):
        if not isinstance(artifact, Mapping):
            errors.append(f"artifact[{index}]_not_object")
            continue
        relative = _safe_relative(str(artifact.get("path") or ""))
        if relative is None:
            errors.append(f"artifact[{index}]_path_invalid")
            continue
        if relative in seen_paths:
            errors.append(f"artifact_path_duplicate:{relative}")
        seen_paths.add(relative)
        path = root / relative
        expected_sha = artifact.get("sha256")
        exists = path.is_file()
        actual_sha = _sha256_file(path) if exists else None
        actual_size = int(path.stat().st_size) if exists else None
        digest_ok = (
            exists
            and isinstance(expected_sha, str)
            and bool(SHA256_RE.fullmatch(expected_sha))
            and actual_sha == expected_sha
        )
        size_ok = exists and artifact.get("bytes") == actual_size
        if not exists:
            errors.append(f"artifact_missing:{relative}")
        elif not digest_ok:
            errors.append(f"artifact_sha256_mismatch:{relative}")
        elif not size_ok:
            errors.append(f"artifact_size_mismatch:{relative}")
        verified.append(
            {
                "artifact_id": artifact.get("artifact_id"),
                "path": relative,
                "exists": exists,
                "bytes": actual_size,
                "sha256": actual_sha,
                "sha256_matches": digest_ok,
                "bytes_match": size_ok,
            }
        )

    return {
        "ok": not errors,
        "errors": errors,
        "artifact_count": len(artifacts),
        "verified_count": sum(
            item["exists"] and item["sha256_matches"] and item["bytes_match"]
            for item in verified
        ),
        "verified_artifacts": verified,
    }


def _validate_candidate_binding(
    wp7_acceptance: Mapping[str, Any],
    candidate: Mapping[str, Any],
) -> dict[str, Any]:
    errors: list[str] = []
    candidate_id = candidate.get("candidate_id")
    candidate_digest = candidate.get("candidate_digest")
    if candidate.get("candidate_kind") != "release_candidate":
        errors.append("candidate_kind_invalid")
    if candidate.get("official") is not False:
        errors.append("candidate_must_be_non_official")
    if candidate.get("release_manifest") is not False:
        errors.append("candidate_must_not_be_release_manifest")
    if candidate.get("release_ready") is not False:
        errors.append("candidate_release_ready_must_be_false")
    if not isinstance(candidate_id, str) or not candidate_id:
        errors.append("candidate_id_missing")
    if not isinstance(candidate_digest, str) or not SHA256_RE.fullmatch(candidate_digest):
        errors.append("candidate_digest_invalid")
    if wp7_acceptance.get("candidate_id") != candidate_id:
        errors.append("wp7_candidate_id_mismatch")
    if wp7_acceptance.get("candidate_digest") != candidate_digest:
        errors.append("wp7_candidate_digest_mismatch")
    if not isinstance(candidate.get("assets"), list) or not candidate.get("assets"):
        errors.append("candidate_assets_missing")
    if wp7_acceptance.get("release_ready") is not False:
        errors.append("wp7_release_ready_must_be_false")
    if wp7_acceptance.get("schema_version") != WP7_ACCEPTANCE_SCHEMA:
        errors.append("wp7_acceptance_schema_invalid")
    return {
        "ok": not errors,
        "errors": errors,
        "candidate_id": candidate_id,
        "candidate_digest": candidate_digest,
        "official": candidate.get("official"),
        "release_manifest": candidate.get("release_manifest"),
        "release_ready": candidate.get("release_ready"),
    }


def _blocker_snapshot(blockers: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    ids = [str(item.get("blocker_id") or "") for item in blockers]
    unresolved = [
        item
        for item in blockers
        if item.get("current_status") != "verified_resolved"
    ]
    return {
        "blocker_count": len(blockers),
        "blocker_ids": ids,
        "blocker_ids_unique": len(ids) == len(set(ids)) and all(ids),
        "resolved_blocker_ids": [
            blocker_id
            for blocker_id, item in zip(ids, blockers, strict=True)
            if item.get("current_status") == "verified_resolved"
        ],
        "unresolved_blocker_ids": [
            str(item.get("blocker_id") or "") for item in unresolved
        ],
        "unresolved_blocker_count": len(unresolved),
        "formal_release_blocking_count_current": sum(
            bool(item.get("blocks_formal_release")) for item in unresolved
        ),
        "core_agent_blocking_count_current": sum(
            bool(item.get("blocks_core_agent_platform_delivery")) for item in unresolved
        ),
        "status_counts": dict(
            sorted(
                Counter(str(item.get("current_status") or "unknown") for item in blockers).items()
            )
        ),
    }


def _validate_blocker_consistency(
    blockers: Sequence[Mapping[str, Any]],
    *,
    wp7_acceptance: Mapping[str, Any],
    wp6_matrix: Mapping[str, Any],
) -> dict[str, Any]:
    errors: list[str] = []
    snapshot = _blocker_snapshot(blockers)
    if not blockers:
        errors.append("blockers_missing")
    if not snapshot["blocker_ids_unique"]:
        errors.append("blocker_ids_invalid_or_duplicate")

    expected_fields = {
        "blocker_count": snapshot["blocker_count"],
        "unresolved_blocker_count": snapshot["unresolved_blocker_count"],
        "formal_release_blocking_count_current": snapshot[
            "formal_release_blocking_count_current"
        ],
        "core_agent_blocking_count_current": snapshot[
            "core_agent_blocking_count_current"
        ],
    }
    wp7_summary = wp7_acceptance.get("summary")
    if isinstance(wp7_summary, Mapping):
        for field, actual in expected_fields.items():
            wp7_field = {
                "blocker_count": "wp6_blocker_count",
                "unresolved_blocker_count": "wp6_unresolved_blocker_count",
            }.get(field, field)
            if wp7_field in wp7_summary and wp7_summary.get(wp7_field) != actual:
                errors.append(f"wp7_summary_mismatch:{wp7_field}")
    else:
        errors.append("wp7_summary_missing")

    matrix_summary = wp6_matrix.get("summary")
    if isinstance(matrix_summary, Mapping):
        for field, actual in expected_fields.items():
            if field in matrix_summary and matrix_summary.get(field) != actual:
                errors.append(f"wp6_summary_mismatch:{field}")
    else:
        errors.append("wp6_summary_missing")

    mandatory_preserved_count = sum(
        bool(item.get("mandatory_preserved")) for item in blockers
    )
    if isinstance(matrix_summary, Mapping) and "mandatory_gate_count" in matrix_summary:
        if matrix_summary.get("mandatory_gate_count") != mandatory_preserved_count:
            errors.append("mandatory_gate_count_mismatch")

    return {
        "ok": not errors,
        "errors": errors,
        "snapshot": snapshot,
        "mandatory_preserved_count": mandatory_preserved_count,
    }


def _classify_unresolved_blocker(blocker: Mapping[str, Any]) -> tuple[str, str]:
    status = str(blocker.get("current_status") or "unknown")
    title = str(blocker.get("title") or "")
    title_lower = title.lower()
    mandatory_id = str(blocker.get("mandatory_id") or "")
    responsibility = str(blocker.get("responsibility_category") or "")

    if status == "deferred":
        return "keep_deferred", "维持延期或排除状态，不为补齐清单而下载或启用资产。"
    if status == "external_dependency" and (
        "holdout" in title_lower or "人工真值" in title or "科学验证" in title
    ):
        return (
            "external_scientific_validation",
            "确定独立数据来源、标注、隔离和锁定方案；未获授权不得生成或运行。",
        )
    if status == "external_dependency" or responsibility == "许可":
        return (
            "external_authorization",
            "准备审批材料并等待有权限主体出具正式证据；本报告不等于授权。",
        )
    if mandatory_id == "formal_release_manifest_missing" or "release manifest" in title_lower:
        return (
            "formal_release_gate",
            "保持正式 Release Manifest 不存在，等待全部强制门禁关闭后再创建。",
        )
    if "rollback" in title_lower or "回滚" in title:
        return (
            "rollback_validation",
            "准备上一版本制品、目标环境和恢复检查；另行授权后执行真实回滚验收。",
        )
    return (
        "controlled_engineering",
        "先形成受控变更、路径迁移或隔离验证方案；获授权后再实施并重新取证。",
    )


def build_blocker_action_plan(
    *,
    blockers: Sequence[Mapping[str, Any]],
    generated_at: str,
) -> dict[str, Any]:
    """Turn unresolved blockers into explicit WP8 work packets without closing them."""

    actions: list[dict[str, Any]] = []
    resolved_preserved: list[dict[str, Any]] = []
    for blocker in blockers:
        blocker_id = str(blocker.get("blocker_id") or "")
        status = str(blocker.get("current_status") or "unknown")
        if status == "verified_resolved":
            resolved_preserved.append(
                {
                    "blocker_id": blocker_id,
                    "title": blocker.get("title"),
                    "current_status": status,
                    "preserved": True,
                }
            )
            continue

        workstream, next_step = _classify_unresolved_blocker(blocker)
        evidence = []
        for key in ("closure_conditions", "acceptance_criteria"):
            value = blocker.get(key)
            if isinstance(value, list):
                for item in value:
                    text = str(item).strip()
                    if text and text not in evidence:
                        evidence.append(text)
        actions.append(
            {
                "blocker_id": blocker_id,
                "title": blocker.get("title"),
                "current_status": status,
                "status_after_wp8": status,
                "closed_by_wp8": False,
                "wp8_workstream": workstream,
                "priority": blocker.get("priority"),
                "risk_level": blocker.get("risk_level"),
                "owner_work_package": blocker.get("owner_work_package"),
                "responsibility_category": blocker.get("responsibility_category"),
                "blocks_formal_release": bool(blocker.get("blocks_formal_release")),
                "blocks_core_agent_platform_delivery": bool(
                    blocker.get("blocks_core_agent_platform_delivery")
                ),
                "asset_or_capability": list(blocker.get("asset_or_capability") or []),
                "closure_conditions": list(blocker.get("closure_conditions") or []),
                "acceptance_criteria": list(blocker.get("acceptance_criteria") or []),
                "required_evidence": evidence,
                "local_read_only_next_step": next_step,
                "closure_requires_authorized_change": workstream
                not in {"keep_deferred"},
                "source_evidence_refs": list(blocker.get("evidence_refs") or []),
                "approval_recorded": False,
            }
        )

    workstream_counts = Counter(item["wp8_workstream"] for item in actions)
    status_counts = Counter(item["current_status"] for item in actions)
    return {
        "schema_version": WP8_ACTION_PLAN_SCHEMA,
        "generated_at": generated_at,
        "stage": "WP8.0",
        "scope": "unresolved_release_blockers_to_action_packets",
        "summary": {
            "source_blocker_count": len(blockers),
            "unresolved_action_count": len(actions),
            "resolved_preserved_count": len(resolved_preserved),
            "closed_by_wp8_count": 0,
            "formal_release_blocking_action_count": sum(
                item["blocks_formal_release"] for item in actions
            ),
            "core_agent_blocking_action_count": sum(
                item["blocks_core_agent_platform_delivery"] for item in actions
            ),
            "workstream_counts": dict(sorted(workstream_counts.items())),
            "status_counts": dict(sorted(status_counts.items())),
        },
        "actions": actions,
        "resolved_preserved": resolved_preserved,
        "release_ready": False,
        "formal_release_manifest_created": False,
        "authorization_recorded": False,
    }


def build_wp8_baseline(
    root: Path,
    *,
    wp7_dir: Path,
    wp6_dir: Path,
    generated_at: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any], list[Mapping[str, Any]]]:
    """Build the WP8.0 source reconciliation and blocker action plan."""

    project_root = root.resolve()
    wp7_path = _resolve_project_path(project_root, wp7_dir)
    wp6_path = _resolve_project_path(project_root, wp6_dir)
    generated_at = generated_at or _utc_now()

    wp7_acceptance_path = wp7_path / WP7_ACCEPTANCE_NAME
    wp7_artifact_manifest_path = wp7_path / WP7_ARTIFACT_MANIFEST_NAME
    candidate_path = wp7_path / WP7_CANDIDATE_MANIFEST_NAME
    blocker_matrix_path = wp6_path / WP6_BLOCKER_MATRIX_NAME
    wp6_acceptance_path = wp6_path / WP6_ACCEPTANCE_NAME

    wp7_acceptance = _read_json(wp7_acceptance_path)
    wp7_artifact_manifest = _read_json(wp7_artifact_manifest_path)
    candidate = _read_json(candidate_path)
    blocker_matrix = _read_json(blocker_matrix_path)
    wp6_acceptance = _read_json(wp6_acceptance_path)

    blockers = blocker_matrix.get("blockers") if isinstance(blocker_matrix, Mapping) else None
    if not isinstance(blockers, list) or not all(isinstance(item, Mapping) for item in blockers):
        raise Stage20WP8ReleaseClosureError("blocker_matrix_blockers_invalid")

    artifact_validation = validate_wp7_artifact_manifest(
        project_root,
        manifest=wp7_artifact_manifest,
    )
    candidate_validation = _validate_candidate_binding(wp7_acceptance, candidate)
    blocker_validation = _validate_blocker_consistency(
        blockers,
        wp7_acceptance=wp7_acceptance,
        wp6_matrix=blocker_matrix,
    )
    formal_manifest_path = project_root / FORMAL_RELEASE_MANIFEST_REL
    formal_manifest_absent = not formal_manifest_path.exists()

    errors: list[str] = []
    errors.extend(artifact_validation["errors"])
    errors.extend(candidate_validation["errors"])
    errors.extend(blocker_validation["errors"])
    if not formal_manifest_absent:
        errors.append("formal_release_manifest_unexpectedly_exists")
    if wp7_acceptance.get("status") != "demo_ready_with_restrictions":
        errors.append("wp7_decision_unexpected")
    if wp6_acceptance.get("release_ready") is not False:
        errors.append("wp6_release_ready_must_be_false")
    if blocker_matrix.get("release_ready") is not False:
        errors.append("blocker_matrix_release_ready_must_be_false")

    snapshot = blocker_validation["snapshot"]
    baseline_ok = not errors
    baseline = {
        "schema_version": WP8_BASELINE_SCHEMA,
        "generated_at": generated_at,
        "stage": "WP8.0",
        "status": (
            "baseline_verified_release_blocked"
            if baseline_ok
            else "invalid_source_state"
        ),
        "scope": (
            "只读核对 WP7 证据、候选绑定和剩余阻断，并形成 WP8 关闭行动清单；"
            "不改变业务实现、环境、模型、数据权限或正式发布状态。"
        ),
        "basis_note": (
            "现有 mat-ai-change-codex-s20.md 规划止于 WP7。WP8.0 只建立发布收口基线，"
            "不把进入 WP8 解释为授权正式发布。"
        ),
        "source_refs": {
            "wp7_acceptance": _source_ref(project_root, wp7_acceptance_path),
            "wp7_artifact_manifest": _source_ref(
                project_root, wp7_artifact_manifest_path
            ),
            "wp7_candidate": _source_ref(project_root, candidate_path),
            "wp6_blocker_matrix": _source_ref(project_root, blocker_matrix_path),
            "wp6_acceptance": _source_ref(project_root, wp6_acceptance_path),
        },
        "source_validation": {
            "ok": baseline_ok,
            "errors": errors,
            "wp7_artifact_manifest": {
                "ok": artifact_validation["ok"],
                "artifact_count": artifact_validation["artifact_count"],
                "verified_count": artifact_validation["verified_count"],
            },
            "candidate_binding": candidate_validation,
            "blocker_consistency": {
                "ok": blocker_validation["ok"],
                "errors": blocker_validation["errors"],
                "mandatory_preserved_count": blocker_validation[
                    "mandatory_preserved_count"
                ],
            },
            "formal_release_manifest": {
                "path": FORMAL_RELEASE_MANIFEST_REL.as_posix(),
                "exists": not formal_manifest_absent,
                "created_by_wp8": False,
            },
        },
        "baseline_summary": {
            "wp7_status": wp7_acceptance.get("status"),
            "wp7_candidate_asset_count": (
                (wp7_acceptance.get("summary") or {}).get("candidate_asset_count")
                if isinstance(wp7_acceptance.get("summary"), Mapping)
                else None
            ),
            "source_blocker_count": snapshot["blocker_count"],
            "resolved_blocker_count": len(snapshot["resolved_blocker_ids"]),
            "unresolved_blocker_count": snapshot["unresolved_blocker_count"],
            "formal_release_blocking_count_current": snapshot[
                "formal_release_blocking_count_current"
            ],
            "core_agent_blocking_count_current": snapshot[
                "core_agent_blocking_count_current"
            ],
            "blocker_status_counts": snapshot["status_counts"],
            "stage8_open_gate_ids": list(
                (wp7_acceptance.get("summary") or {}).get("stage8_open_gate_ids") or []
            ),
            "release_ready": False,
            "formal_release_manifest_created": False,
        },
        "blocker_inventory": {
            "all_blocker_ids": snapshot["blocker_ids"],
            "resolved_blocker_ids": snapshot["resolved_blocker_ids"],
            "unresolved_blocker_ids": snapshot["unresolved_blocker_ids"],
        },
        "wp8_0_completed": baseline_ok,
        "release_ready": False,
        "formal_release_manifest_created": False,
        "boundaries": {
            "existing_model_or_environment_modified": False,
            "model_or_data_downloaded": False,
            "model_training_executed": False,
            "production_service_or_database_modified": False,
            "data_access_level_changed": False,
            "matcurvs_holdout_modified_or_executed": False,
            "git_write_performed": False,
            "formal_release_manifest_created": False,
        },
    }

    action_plan = build_blocker_action_plan(
        blockers=blockers,
        generated_at=generated_at,
    )
    return baseline, action_plan, blockers


def _escape_table(value: Any) -> str:
    return str(value or "").replace("|", "\\|").replace("\n", " ")


def build_wp8_baseline_report(
    baseline: Mapping[str, Any],
    action_plan: Mapping[str, Any],
) -> str:
    summary = baseline["baseline_summary"]
    validation = baseline["source_validation"]
    actions = action_plan.get("actions") or []
    workstream_labels = {
        "controlled_engineering": "受控工程变更",
        "external_authorization": "外部授权/许可",
        "external_scientific_validation": "独立科学验证",
        "formal_release_gate": "正式发布门禁",
        "rollback_validation": "真实回滚验证",
        "keep_deferred": "保持延期/排除",
    }

    lines = [
        "# WP8.0 发布收口基线报告",
        "",
        f"生成时间：`{baseline.get('generated_at')}`",
        "",
        "## 结论",
        "",
        f"- WP8.0 状态：`{baseline.get('status')}`。",
        "- WP7 的正式判定保持不变：`demo_ready_with_restrictions`、`release_ready=false`。",
        f"- WP6 阻断共 {summary['source_blocker_count']} 项：{summary['resolved_blocker_count']} 项已解除，{summary['unresolved_blocker_count']} 项保留。",
        f"- 未关闭阻断中，{summary['formal_release_blocking_count_current']} 项阻断正式发布，{summary['core_agent_blocking_count_current']} 项阻断核心 Agent 交付。",
        "- 本轮未关闭任何阻断，也未创建正式 Release Manifest；进入 WP8 不代表正式发布授权。",
        "",
        "现有 `mat-ai-change-codex-s20.md` 的规划止于 WP7。WP8.0 只做发布收口基线，把剩余问题转成可执行、可复核的关闭清单，不扩展产品功能。",
        "",
        "## 来源一致性",
        "",
        f"- WP7 产物清单：{validation['wp7_artifact_manifest']['verified_count']}/{validation['wp7_artifact_manifest']['artifact_count']} 个文件存在且 SHA-256 一致。",
        f"- 候选绑定：{'通过' if validation['candidate_binding']['ok'] else '未通过'}；候选仍为非正式、`release_manifest=false`、`release_ready=false`。",
        f"- 阻断计数：{'一致' if validation['blocker_consistency']['ok'] else '不一致'}；源文件、WP7 报告和阻断矩阵没有丢失条目。",
        f"- 正式 Release Manifest：{'不存在' if not validation['formal_release_manifest']['exists'] else '存在（异常）'}。",
        "",
        "## 未关闭阻断与 WP8 处理路径",
        "",
        "| ID | 当前状态 | 优先级 | WP8 路径 | 关闭前必须取得 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for item in actions:
        required = "；".join(item.get("closure_conditions") or []) or "需补充可验证证据"
        lines.append(
            "| "
            + " | ".join(
                [
                    _escape_table(item.get("blocker_id")),
                    _escape_table(item.get("current_status")),
                    _escape_table(item.get("priority")),
                    _escape_table(workstream_labels.get(item.get("wp8_workstream"), item.get("wp8_workstream"))),
                    _escape_table(required),
                ]
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## 工作流分布",
            "",
        ]
    )
    for workstream, count in (action_plan.get("summary") or {}).get(
        "workstream_counts", {}
    ).items():
        lines.append(
            f"- {workstream_labels.get(workstream, workstream)}：{count} 项。"
        )

    lines.extend(
        [
            "",
            "## 当前发布判断",
            "",
            "- 核心平台继续按 WP7 的有限制演示口径使用。",
            "- 数据仍为 `local_audit`，未提升到生产访问。",
            "- 模型、环境、许可、人工真值 Holdout 和真实回滚证据未在本轮改变。",
            "- `release_ready=false`，正式发布保持阻断。",
            "",
            "## 下一步与暂停点",
            "",
            "WP8.1 及后续工作包没有在本次 WP8.0 基线中自动启动。后续如果继续，应先从行动清单中选取允许本地实施的工作包，并在实施前写明变更范围、影响、回滚和验收条件；外部许可、生产授权、真实回滚和独立人工真值仍必须由有权限的主体提供证据。",
            "",
            "## 交付物",
            "",
            "- `wp8_baseline.json`：来源摘要、WP7 一致性检查和当前发布判断。",
            "- `wp8_blocker_action_plan.json`：每项未关闭阻断的处理路径、关闭条件和证据要求。",
            "- `WP8.0_RELEASE_CLOSURE_BASELINE.md`：本报告。",
            "- `wp8_artifact_manifest.json`：上述文件的大小与 SHA-256。",
            "",
            "本阶段完成后暂停，等待人工确认 WP8.1 范围。未执行 Git add、commit、push、merge 或 tag，未创建正式 Release Manifest，未修改生产服务、数据库、模型权重、依赖环境或 MatCurvs Holdout。",
            "",
        ]
    )
    return "\n".join(lines)


def build_wp8_artifact_manifest(
    root: Path,
    *,
    artifact_paths: Sequence[Path],
    generated_at: str,
) -> dict[str, Any]:
    artifacts: list[dict[str, Any]] = []
    for path in artifact_paths:
        relative = _project_relative(root, path)
        if not path.is_file():
            raise Stage20WP8ReleaseClosureError(f"artifact_missing:{relative}")
        artifacts.append(
            {
                "artifact_id": f"WP8-ART-{len(artifacts) + 1:03d}",
                "path": relative,
                "exists": True,
                "bytes": int(path.stat().st_size),
                "sha256": _sha256_file(path),
            }
        )
    return {
        "schema_version": WP8_ARTIFACT_MANIFEST_SCHEMA,
        "generated_at": generated_at,
        "stage": "WP8.0",
        "official": False,
        "release_manifest": False,
        "release_ready": False,
        "artifact_count": len(artifacts),
        "all_artifacts_present": True,
        "missing_count": 0,
        "missing_paths": [],
        "self_reference_note": "The artifact manifest does not include its own SHA-256.",
        "artifacts": artifacts,
    }


def validate_wp8_artifact_manifest(
    root: Path,
    *,
    manifest: Mapping[str, Any],
) -> dict[str, Any]:
    errors: list[str] = []
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        errors.append("artifacts_missing")
        artifacts = []
    if manifest.get("schema_version") != WP8_ARTIFACT_MANIFEST_SCHEMA:
        errors.append("schema_version_invalid")
    if manifest.get("artifact_count") != len(artifacts):
        errors.append("artifact_count_mismatch")
    if manifest.get("all_artifacts_present") is not True or manifest.get("missing_count") != 0:
        errors.append("artifact_presence_summary_invalid")
    if manifest.get("release_ready") is not False:
        errors.append("release_ready_must_be_false")
    if manifest.get("formal_release_manifest_created") is True:
        errors.append("formal_release_manifest_must_not_be_created")

    verified = 0
    for index, artifact in enumerate(artifacts):
        if not isinstance(artifact, Mapping):
            errors.append(f"artifact[{index}]_not_object")
            continue
        relative = _safe_relative(str(artifact.get("path") or ""))
        if relative is None:
            errors.append(f"artifact[{index}]_path_invalid")
            continue
        path = root / relative
        if not path.is_file():
            errors.append(f"artifact_missing:{relative}")
            continue
        if artifact.get("bytes") != int(path.stat().st_size):
            errors.append(f"artifact_size_mismatch:{relative}")
            continue
        if artifact.get("sha256") != _sha256_file(path):
            errors.append(f"artifact_sha256_mismatch:{relative}")
            continue
        verified += 1
    return {"ok": not errors, "errors": errors, "verified_count": verified}


def run_stage20_wp8_baseline(
    *,
    root: str | Path = ROOT,
    wp7_dir: str | Path | None = None,
    wp6_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Create WP8.0 artifacts, refusing to overwrite an existing result."""

    project_root = Path(root).expanduser().resolve()
    wp7_path = _resolve_directory(project_root, wp7_dir, DEFAULT_WP7_DIR_REL)
    wp6_path = _resolve_directory(project_root, wp6_dir, DEFAULT_WP6_DIR_REL)
    destination = _resolve_directory(
        project_root,
        output_dir,
        DEFAULT_OUTPUT_DIR_REL,
    )
    output_paths = {
        "baseline": destination / WP8_BASELINE_JSON_NAME,
        "action_plan": destination / WP8_ACTION_PLAN_JSON_NAME,
        "report": destination / WP8_FINAL_REPORT_NAME,
        "artifact_manifest": destination / WP8_ARTIFACT_MANIFEST_NAME,
    }
    existing = [path for path in output_paths.values() if path.exists()]
    if existing:
        raise Stage20WP8ReleaseClosureError(
            f"wp8_outputs_exist:{existing[0].name}"
        )

    baseline, action_plan, _ = build_wp8_baseline(
        project_root,
        wp7_dir=wp7_path,
        wp6_dir=wp6_path,
    )
    if not baseline.get("wp8_0_completed"):
        errors = (baseline.get("source_validation") or {}).get("errors") or []
        raise Stage20WP8ReleaseClosureError(
            "wp8_baseline_invalid:" + ",".join(str(item) for item in errors[:5])
        )

    _write_json_atomic(output_paths["baseline"], baseline)
    _write_json_atomic(output_paths["action_plan"], action_plan)
    report = build_wp8_baseline_report(baseline, action_plan)
    _write_text_atomic(output_paths["report"], report)

    artifact_manifest = build_wp8_artifact_manifest(
        project_root,
        artifact_paths=[
            output_paths["baseline"],
            output_paths["action_plan"],
            output_paths["report"],
        ],
        generated_at=str(baseline["generated_at"]),
    )
    _write_json_atomic(output_paths["artifact_manifest"], artifact_manifest)
    manifest_validation = validate_wp8_artifact_manifest(
        project_root,
        manifest=artifact_manifest,
    )
    if not manifest_validation["ok"]:
        raise Stage20WP8ReleaseClosureError(
            "wp8_artifact_manifest_invalid:"
            + ",".join(manifest_validation["errors"])
        )

    return {
        "ok": True,
        "status": baseline["status"],
        "wp8_0_completed": baseline["wp8_0_completed"],
        "release_ready": False,
        "formal_release_manifest_created": False,
        "source_blocker_count": baseline["baseline_summary"]["source_blocker_count"],
        "unresolved_blocker_count": baseline["baseline_summary"][
            "unresolved_blocker_count"
        ],
        "closed_by_wp8_count": 0,
        "artifacts": {
            name: _project_relative(project_root, path)
            for name, path in output_paths.items()
        },
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build the Stage 20 WP8.0 release-closure baseline."
    )
    parser.add_argument("--root", default=str(ROOT), help="Project root")
    parser.add_argument("--wp7-dir", default=None, help="WP7 artifact directory")
    parser.add_argument("--wp6-dir", default=None, help="WP6.6.5 artifact directory")
    parser.add_argument("--output-dir", default=None, help="WP8 output directory")
    parser.add_argument("--json", action="store_true", help="Print JSON result")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        result = run_stage20_wp8_baseline(
            root=args.root,
            wp7_dir=args.wp7_dir,
            wp6_dir=args.wp6_dir,
            output_dir=args.output_dir,
        )
    except (Stage20WP8ReleaseClosureError, OSError, ValueError) as exc:
        payload = {"ok": False, "error": str(exc)}
        print(json.dumps(payload, ensure_ascii=False) if args.json else payload)
        return 2

    if args.json:
        print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    else:
        print(
            f"status={result['status']} "
            f"wp8_0_completed={result['wp8_0_completed']} "
            f"unresolved_blockers={result['unresolved_blocker_count']} "
            "release_ready=false"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
