"""Stage 20 WP3 audit for the three remaining Stage 8 release gates.

The audit binds the WP2 release candidate to source, model, data, runtime,
dependency and verification evidence, then evaluates the Evidence Fusion
Holdout and rollback gates. It is read-only with respect to historical
evidence, production assets and the MatCurvs locked Holdout.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import hashlib
import json
import math
import re
import subprocess
from pathlib import Path
from typing import Any

from matcurvs_patch.runtime.stage20_release_candidate import (
    DEFAULT_OUTPUT_DIR_REL as WP2_OUTPUT_DIR_REL,
    FORMAL_RELEASE_MANIFEST_REL,
    INVENTORY_NAME as CANDIDATE_INVENTORY_NAME,
    SOURCE_ROOTS,
    SOURCE_TOP_LEVEL_FILES,
    validate_release_candidate_inventory,
)


CLOSURE_SCHEMA = "mat-ai/stage20-stage8-gate-closure/v1"
CHECK_SCHEMA = "mat-ai/stage20-stage8-gate-closure-check/v1"
DEFAULT_OUTPUT_DIR_REL = Path("docs/release/stage20/stage8_gate_closure")
REPORT_NAME = "stage8_gate_closure.json"
CURRENT_RELEASE_REPORT_NAME = "current_release_audit.md"
EVIDENCE_FUSION_REPORT_NAME = "evidence_fusion_live_holdout.md"
ROLLBACK_REPORT_NAME = "rollback_validation.md"

CANDIDATE_INVENTORY_REL = WP2_OUTPUT_DIR_REL / CANDIDATE_INVENTORY_NAME
STAGE8_CURRENT_RELEASE_REL = Path("data/reports/stage8/current_release_audit.json")
STAGE8_EVIDENCE_FUSION_REL = Path(
    "data/reports/stage8/evidence_fusion_live_holdout.json"
)
STAGE8_ROLLBACK_REL = Path("data/reports/stage8/rollback_validation.json")
EVIDENCE_FUSION_AVAILABILITY_REL = Path(
    "data/model_optimization_pilot/evidence_fusion_availability_holdout_v1.json"
)
STARRYDATA2_CANDIDATE_SET_REL = Path(
    "data/reports/stage17/stage17_starrydata2_candidate_evaluation_set.json"
)
STAGE19_ROLLBACK_READINESS_REL = Path(
    "data/reports/stage19/stage19_rollback_readiness.json"
)
STAGE19_RELEASE_GATE_AUDIT_REL = Path(
    "data/reports/stage19/stage19_release_gate_audit.json"
)
EVALUATION_PROTOCOL_REL = Path("configs/evaluation/protocol.v1.json")

GATE_IDS = (
    "current_release_audit",
    "evidence_fusion_live_holdout",
    "rollback_validation",
)

STAGE14_19_REPORT_RELS = (
    Path("data/reports/stage14/stage14_acceptance.json"),
    Path("data/reports/stage15/stage15_acceptance.json"),
    Path("data/reports/stage16/stage16_acceptance.json"),
    Path("data/reports/stage17/stage17_acceptance.json"),
    Path("data/reports/stage18/stage18_acceptance.json"),
    Path("data/reports/stage19/stage19_acceptance.json"),
    Path("data/reports/stage19/stage19_release_gate_audit.json"),
    Path("data/reports/stage19/stage19_rollback_readiness.json"),
)

STAGE20_AUDIT_RELS = (
    Path("docs/release/stage20/stage20_baseline_audit.json"),
    Path("docs/release/stage20/stage20_git_change_inventory.json"),
    CANDIDATE_INVENTORY_REL,
)

FILE_VERIFIED_STATUSES = {"verified", "verified_file_digest"}
MODEL_VERIFIED_STATUSES = {"verified", "verified_file_digest"}
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

REQUIRED_WP4_REAL_ROLLBACK_SECTIONS = (
    "environment",
    "before_state",
    "switch",
    "rollback",
    "after_state",
    "health_checks",
    "artifacts",
    "logs",
)

FAILURE_TEXT = {
    "candidate_inventory_missing": "WP2 候选资产清单不存在。",
    "candidate_inventory_invalid": "WP2 候选资产清单无法解析或结构无效。",
    "candidate_inventory_integrity_failed": "WP2 候选资产清单摘要或文件指纹校验失败。",
    "candidate_snapshot_dirty": "候选快照生成时工作树已包含未提交变更。",
    "current_working_tree_dirty": "当前工作树仍有未提交或未跟踪变更。",
    "candidate_git_commit_mismatch": "当前 HEAD 与候选清单记录的 Git Commit 不一致。",
    "source_snapshot_drift": "当前源码与候选快照记录的源码指纹不一致，或包含候选清单未登记的源码文件。",
    "formal_release_manifest_missing": "正式 Release Manifest 不存在。",
    "formal_release_manifest_invalid": "正式 Release Manifest 校验未通过。",
    "required_model_fingerprints_incomplete": "部分必需模型缺少完整文件指纹。",
    "required_data_manifests_incomplete": "部分必需数据或数据 Manifest 尚未完成内容指纹绑定。",
    "data_access_not_authorized_for_release": "材料数据仍为本地审计用途，尚未取得发布访问授权。",
    "runtime_configuration_not_release_bound": "候选仅绑定示例配置，实际运行配置未纳入候选。",
    "installed_environment_not_bound": "依赖清单文件已绑定，但实际安装环境快照尚未纳入候选。",
    "service_runtime_not_probed": "服务配置已登记，但候选运行实例尚未完成探测绑定。",
    "historical_verification_not_candidate_bound": "Stage 14–20 证据存在，但未绑定到干净候选版本。",
    "no_release_eligible_candidate_assets": "候选清单中没有任何资产达到正式发布准入状态。",
    "independent_holdout_manifest_missing": "缺少独立 Evidence Fusion Holdout 的治理 Manifest。",
    "independent_holdout_evaluation_report_missing": "缺少独立 Holdout 的评测报告。",
    "stage8_evidence_fusion_report_not_verified": "现有 Stage 8 Evidence Fusion 报告未通过。",
    "matcurvs_candidate_not_holdout_eligible": "现有 MatCurvs L1 候选审计不满足 Holdout 评测准入条件。",
    "independent_holdout_candidates_missing": "独立 Holdout 候选覆盖不足，当前 MatCurvs L1 覆盖为 0/90。",
    "starrydata2_numeric_curves_not_image_ground_truth": "Starrydata2 当前候选集是数值曲线，缺少图像级人工真值，不能替代图像级 Ground Truth。",
    "human_ground_truth_not_bound": "独立 Holdout 尚未绑定可追溯人工真值。",
    "matcurvs_locked_holdout_cannot_substitute": "MatCurvs 锁定 Holdout 不得作为 Evidence Fusion 的独立 Holdout。",
    "wp4_real_rollback_report_missing": "缺少 WP4 在隔离环境执行真实版本回滚的报告。",
    "previous_stable_release_missing": "缺少可用于回滚的上一稳定版本。",
    "real_rollback_not_verified": "尚未存在真实版本切换、恢复和健康检查证据。",
    "stage19_fixture_is_not_real_rollback": "Stage 19 的临时 Git 夹具只验证计划逻辑，不构成真实回滚。",
    "production_rollback_not_authorized": "生产回滚未获得单独授权；本轮仅允许隔离环境验证。",
}


class Stage20GateClosureError(RuntimeError):
    """Raised when WP3 cannot safely produce or validate its outputs."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_digest(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _read_json(path: Path) -> tuple[Any | None, str | None]:
    if not path.is_file():
        return None, "file_missing"
    try:
        return json.loads(path.read_text(encoding="utf-8")), None
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"{type(exc).__name__}: {exc}"


def _file_evidence(root: Path, relative: str | Path) -> dict[str, Any]:
    rel = Path(relative).as_posix()
    path = root / rel
    if not path.is_file():
        return {
            "path": rel,
            "exists": False,
            "size": None,
            "sha256": None,
        }
    try:
        return {
            "path": rel,
            "exists": True,
            "size": int(path.stat().st_size),
            "sha256": _sha256_file(path),
        }
    except OSError:
        return {
            "path": rel,
            "exists": False,
            "size": None,
            "sha256": None,
        }


def _candidate_inventory_path(value: str | Path | None) -> Path:
    """Normalize an optional project-relative candidate inventory path."""
    if value is None:
        return CANDIDATE_INVENTORY_REL
    candidate = Path(value)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise Stage20GateClosureError(
            "candidate_inventory_path_must_be_project_relative"
        )
    normalized = Path(*candidate.parts) if candidate.parts else Path()
    if not normalized.parts:
        raise Stage20GateClosureError("candidate_inventory_path_empty")
    return normalized


def _stage20_audit_rel_paths(candidate_rel: Path) -> tuple[Path, ...]:
    return (
        Path("docs/release/stage20/stage20_baseline_audit.json"),
        Path("docs/release/stage20/stage20_git_change_inventory.json"),
        candidate_rel,
    )


def _safe_project_relative(root: Path, value: str | Path) -> Path:
    candidate = Path(value).expanduser()
    resolved = candidate.resolve() if candidate.is_absolute() else (root / candidate).resolve()
    try:
        relative = resolved.relative_to(root)
    except ValueError as exc:
        raise Stage20GateClosureError("input_outside_project_root") from exc
    return relative


def _run_git(root: Path, *args: str) -> tuple[int, bytes, bytes]:
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=root,
            capture_output=True,
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return 1, b"", str(exc).encode("utf-8", errors="replace")
    return completed.returncode, completed.stdout, completed.stderr


def _parse_git_entries(payload: bytes) -> list[dict[str, str]]:
    tokens = payload.split(b"\0")
    entries: list[dict[str, str]] = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        index += 1
        if not token:
            continue
        text = token.decode("utf-8", errors="replace")
        if len(text) < 4:
            continue
        entries.append({
            "index_status": text[0],
            "worktree_status": text[1],
            "path": text[3:],
        })
        if text[0] in {"R", "C"} and index < len(tokens):
            entries[-1]["original_path"] = tokens[index].decode(
                "utf-8", errors="replace"
            )
            index += 1
    return entries


def _git_state(root: Path) -> dict[str, Any]:
    head_code, head_raw, _ = _run_git(root, "rev-parse", "--verify", "HEAD")
    branch_code, branch_raw, _ = _run_git(
        root, "rev-parse", "--abbrev-ref", "HEAD"
    )
    status_code, status_raw, _ = _run_git(
        root,
        "status",
        "--porcelain=v1",
        "--untracked-files=all",
        "-z",
    )
    entries = _parse_git_entries(status_raw) if status_code == 0 else []
    head = head_raw.decode("utf-8", errors="replace").strip() if head_code == 0 else None
    branch = (
        branch_raw.decode("utf-8", errors="replace").strip()
        if branch_code == 0
        else None
    )
    return {
        "available": head_code == 0 and status_code == 0,
        "head": head,
        "branch": branch,
        "working_tree_clean": status_code == 0 and not entries,
        "status_entry_count": len(entries),
        "staged_count": sum(
            item["index_status"] not in {" ", "?"} for item in entries
        ),
        "unstaged_count": sum(
            item["worktree_status"] not in {" ", "?"} for item in entries
        ),
        "untracked_count": sum(
            item["index_status"] == "?" and item["worktree_status"] == "?"
            for item in entries
        ),
    }


def _is_source_path(relative: str) -> bool:
    if relative == "config.json":
        return False
    if relative in SOURCE_TOP_LEVEL_FILES:
        return True
    first = Path(relative).parts[0] if Path(relative).parts else ""
    return first in SOURCE_ROOTS


def _visible_source_files(root: Path) -> list[str]:
    code, raw, _ = _run_git(
        root,
        "ls-files",
        "-z",
        "--cached",
        "--others",
        "--exclude-standard",
    )
    paths: set[str] = set()
    if code == 0:
        for token in raw.split(b"\0"):
            if not token:
                continue
            relative = token.decode("utf-8", errors="replace")
            if _is_source_path(relative) and (root / relative).exists():
                paths.add(relative)
    else:
        for name in SOURCE_ROOTS:
            base = root / name
            if not base.is_dir():
                continue
            for path in base.rglob("*"):
                if path.is_file():
                    paths.add(path.relative_to(root).as_posix())
        for name in SOURCE_TOP_LEVEL_FILES:
            if (root / name).is_file():
                paths.add(name)
    return sorted(paths)


def _candidate_source_map(inventory: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    component = ((inventory.get("components") or {}).get("source_code") or {})
    rows = component.get("files") if isinstance(component, Mapping) else None
    if not isinstance(rows, list):
        return {}
    result: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        if isinstance(row, Mapping) and isinstance(row.get("path"), str):
            result[row["path"]] = row
    return result


def _audit_source_drift(
    root: Path,
    inventory: Mapping[str, Any],
) -> dict[str, Any]:
    candidate_files = _candidate_source_map(inventory)
    changed: list[str] = []
    removed: list[str] = []
    unverified: list[str] = []
    unchanged = 0
    for relative, row in candidate_files.items():
        path = root / relative
        if not path.is_file():
            removed.append(relative)
            continue
        stored = str(row.get("sha256") or "")
        if not SHA256_RE.fullmatch(stored):
            unverified.append(relative)
            continue
        try:
            actual = _sha256_file(path)
        except OSError:
            removed.append(relative)
            continue
        if actual == stored:
            unchanged += 1
        else:
            changed.append(relative)
    current = set(_visible_source_files(root))
    added = sorted(current - set(candidate_files))
    return {
        "candidate_file_count": len(candidate_files),
        "current_file_count": len(current),
        "unchanged_file_count": unchanged,
        "changed_file_count": len(changed),
        "removed_file_count": len(removed),
        "added_file_count": len(added),
        "unverified_candidate_file_count": len(unverified),
        "changed_paths": sorted(changed)[:50],
        "removed_paths": sorted(removed)[:50],
        "added_paths": added[:50],
        "unverified_paths": sorted(unverified)[:50],
        "truncated": any(
            count > 50
            for count in (
                len(changed),
                len(removed),
                len(added),
                len(unverified),
            )
        ),
        "matches_candidate": not (changed or removed or added or unverified),
    }


def _asset_rows(
    inventory: Mapping[str, Any],
    asset_types: set[str],
    *,
    required_only: bool = False,
) -> list[dict[str, Any]]:
    assets = inventory.get("assets")
    if not isinstance(assets, list):
        return []
    rows: list[dict[str, Any]] = []
    for asset in assets:
        if not isinstance(asset, Mapping):
            continue
        if asset.get("asset_type") not in asset_types:
            continue
        if required_only and asset.get("required_for_release") is not True:
            continue
        rows.append(dict(asset))
    return rows


def _summarize_assets(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    statuses = Counter(str(row.get("verification_status") or "unknown") for row in rows)
    auth = Counter(str(row.get("authorization_status") or "unknown") for row in rows)
    verified = sum(
        row.get("verification_status") in MODEL_VERIFIED_STATUSES for row in rows
    )
    return {
        "count": len(rows),
        "verified_fingerprint_count": verified,
        "verification_status_counts": dict(sorted(statuses.items())),
        "authorization_status_counts": dict(sorted(auth.items())),
        "missing_or_incomplete": [
            {
                "asset_id": row.get("asset_id"),
                "path": row.get("path"),
                "verification_status": row.get("verification_status"),
                "authorization_status": row.get("authorization_status"),
            }
            for row in rows
            if row.get("verification_status") not in MODEL_VERIFIED_STATUSES
        ],
        "release_eligible_count": sum(bool(row.get("release_eligible")) for row in rows),
    }


def _verification_report_summary(
    root: Path,
    inventory: Mapping[str, Any],
    *,
    candidate_inventory_rel: Path = CANDIDATE_INVENTORY_REL,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    component = ((inventory.get("components") or {}).get("verification") or {})
    candidate_reports = component.get("reports") if isinstance(component, Mapping) else []
    lookup: dict[str, Mapping[str, Any]] = {}
    if isinstance(candidate_reports, list):
        for row in candidate_reports:
            if isinstance(row, Mapping) and isinstance(row.get("path"), str):
                lookup[row["path"]] = row
    linked: list[dict[str, Any]] = []
    for relative in (
        *STAGE14_19_REPORT_RELS,
        *_stage20_audit_rel_paths(candidate_inventory_rel),
    ):
        rel = relative.as_posix()
        evidence = _file_evidence(root, rel)
        row = lookup.get(rel, {})
        linked.append({
            **evidence,
            "report_status": row.get("report_status"),
            "report_ok": row.get("report_ok"),
            "bound_to_clean_candidate_commit": bool(
                row.get("bound_to_clean_candidate_commit")
            ),
        })
    bound_count = sum(
        bool(item.get("bound_to_clean_candidate_commit")) for item in linked
    )
    summary = {
        "linked_report_count": len(linked),
        "existing_report_count": sum(bool(item.get("exists")) for item in linked),
        "candidate_bound_report_count": bound_count,
        "component_candidate_bound_unit_test_aggregate_present": bool(
            component.get("candidate_bound_unit_test_aggregate_present")
        )
        if isinstance(component, Mapping)
        else False,
    }
    return linked, summary


def _assess_current_release_gate(
    root: Path,
    *,
    generated_at: str,
    candidate_inventory_rel: Path = CANDIDATE_INVENTORY_REL,
) -> dict[str, Any]:
    inventory_evidence = _file_evidence(root, candidate_inventory_rel)
    blocking: list[str] = []
    checks: dict[str, Any] = {
        "candidate_inventory": {
            "path": candidate_inventory_rel.as_posix(),
            **inventory_evidence,
            "valid": False,
        }
    }
    asset_version: dict[str, Any] = {
        "candidate_id": None,
        "candidate_digest": None,
        "candidate_inventory_sha256": inventory_evidence.get("sha256"),
        "git_commit": None,
        "current_git_commit": None,
        "branch": None,
        "source_manifest_digest": None,
        "model_manifest": None,
        "data_manifests": [],
        "runtime_configuration": None,
        "dependency_manifests": [],
    }
    candidate: Mapping[str, Any] | None = None
    inventory_path = root / candidate_inventory_rel
    if not inventory_path.is_file():
        blocking.append("candidate_inventory_missing")
    else:
        payload, error = _read_json(inventory_path)
        if error or not isinstance(payload, Mapping):
            blocking.append("candidate_inventory_invalid")
            checks["candidate_inventory"]["error"] = error or "root_must_be_object"
        else:
            candidate = payload
            validation = validate_release_candidate_inventory(
                payload,
                root=root,
                verify_files=True,
            )
            checks["candidate_inventory"].update({
                "valid": bool(validation.get("ok")),
                "validation": validation,
            })
            if not validation.get("ok"):
                blocking.append("candidate_inventory_integrity_failed")
            asset_version.update({
                "candidate_id": payload.get("candidate_id"),
                "candidate_digest": payload.get("candidate_digest"),
            })

    current_git = _git_state(root)
    asset_version["current_git_commit"] = current_git.get("head")
    asset_version["branch"] = current_git.get("branch")
    checks["git"] = {
        "candidate": {},
        "current": current_git,
        "head_matches_candidate": False,
    }
    if candidate is not None:
        candidate_git = candidate.get("git") if isinstance(candidate.get("git"), Mapping) else {}
        current_head = current_git.get("head")
        candidate_head = candidate_git.get("head")
        checks["git"]["candidate"] = dict(candidate_git)
        checks["git"]["head_matches_candidate"] = bool(
            current_head and candidate_head and current_head == candidate_head
        )
        asset_version["git_commit"] = candidate_head
        asset_version["current_git_commit"] = current_head
        asset_version["branch"] = current_git.get("branch")
        if candidate_git.get("working_tree_clean") is not True:
            blocking.append("candidate_snapshot_dirty")
        if current_git.get("working_tree_clean") is not True:
            blocking.append("current_working_tree_dirty")
        if not checks["git"]["head_matches_candidate"]:
            blocking.append("candidate_git_commit_mismatch")

        source_component = ((candidate.get("components") or {}).get("source_code") or {})
        source_map = _candidate_source_map(candidate)
        drift = _audit_source_drift(root, candidate)
        checks["source_fingerprint"] = {
            "source_manifest_digest": source_component.get("source_manifest_digest")
            if isinstance(source_component, Mapping)
            else None,
            "source_file_count": len(source_map),
            **drift,
        }
        asset_version["source_manifest_digest"] = (
            source_component.get("source_manifest_digest")
            if isinstance(source_component, Mapping)
            else None
        )
        if not drift.get("matches_candidate"):
            blocking.append("source_snapshot_drift")

        model_manifest_row = source_map.get("deploy/model_assets.manifest.json")
        asset_version["model_manifest"] = {
            "path": "deploy/model_assets.manifest.json",
            "sha256": model_manifest_row.get("sha256")
            if isinstance(model_manifest_row, Mapping)
            else None,
        }

        required_models = _asset_rows(
            candidate, {"model"}, required_only=True
        )
        model_summary = _summarize_assets(required_models)
        checks["model_fingerprints"] = model_summary
        if model_summary["missing_or_incomplete"]:
            blocking.append("required_model_fingerprints_incomplete")

        required_data = _asset_rows(candidate, {"data"}, required_only=True)
        data_summary = _summarize_assets(required_data)
        data_manifests = _asset_rows(
            candidate, {"data_manifest", "dataset_control"}
        )
        manifest_summary = _summarize_assets(data_manifests)
        data_component = ((candidate.get("components") or {}).get("data_assets") or {})
        data_summary.update({
            "manifest_count": manifest_summary["count"],
            "manifest_verified_count": manifest_summary["verified_fingerprint_count"],
            "manifest_missing_or_incomplete": manifest_summary["missing_or_incomplete"],
            "production_access_authorized": bool(
                data_component.get("production_access_authorized")
                if isinstance(data_component, Mapping)
                else False
            ),
        })
        checks["data_manifests"] = data_summary
        asset_version["data_manifests"] = [
            {
                "asset_id": row.get("asset_id"),
                "path": row.get("path"),
                "sha256": row.get("sha256"),
                "verification_status": row.get("verification_status"),
            }
            for row in required_data
        ]
        if data_summary["missing_or_incomplete"] or manifest_summary[
            "missing_or_incomplete"
        ]:
            blocking.append("required_data_manifests_incomplete")
        if not data_summary["production_access_authorized"]:
            blocking.append("data_access_not_authorized_for_release")

        runtime_rows = _asset_rows(candidate, {"runtime"})
        runtime_config_rows = _asset_rows(candidate, {"runtime_configuration"})
        dependency_rows = _asset_rows(candidate, {"dependency_manifest"})
        runtime_component = ((candidate.get("components") or {}).get("runtime") or {})
        config_evidence = []
        local_config_excluded = False
        for row in runtime_config_rows:
            details = row.get("details") if isinstance(row.get("details"), Mapping) else {}
            local_config_excluded = local_config_excluded or bool(
                details.get("local_config_excluded")
            )
            config_evidence.append({
                "asset_id": row.get("asset_id"),
                "path": row.get("path"),
                "sha256": row.get("sha256"),
                "verification_status": row.get("verification_status"),
                "local_config_excluded": bool(details.get("local_config_excluded")),
            })
        dependency_summary = _summarize_assets(dependency_rows)
        installed_environment_bound = bool(
            isinstance(runtime_component, Mapping)
            and (
                runtime_component.get("installed_packages")
                or runtime_component.get("environment_snapshot")
                or runtime_component.get("dependency_lock")
            )
        )
        checks["runtime_and_dependencies"] = {
            "runtime_assets": [
                {
                    "asset_id": row.get("asset_id"),
                    "version": row.get("version"),
                    "verification_status": row.get("verification_status"),
                }
                for row in runtime_rows
            ],
            "runtime_configuration": config_evidence,
            "local_runtime_config_excluded": local_config_excluded,
            "dependency_manifests": dependency_summary,
            "installed_environment_bound": installed_environment_bound,
        }
        asset_version["runtime_configuration"] = config_evidence
        asset_version["dependency_manifests"] = [
            {
                "asset_id": row.get("asset_id"),
                "path": row.get("path"),
                "sha256": row.get("sha256"),
                "verification_status": row.get("verification_status"),
            }
            for row in dependency_rows
        ]
        if local_config_excluded or not config_evidence:
            blocking.append("runtime_configuration_not_release_bound")
        if not installed_environment_bound:
            blocking.append("installed_environment_not_bound")

        service_component = ((candidate.get("components") or {}).get("services") or {})
        service_rows = _asset_rows(candidate, {"service"})
        checks["services"] = {
            "service_count": len(service_rows),
            "mcp_server_count": service_component.get("mcp_server_count")
            if isinstance(service_component, Mapping)
            else None,
            "runtime_probe_performed": bool(
                service_component.get("runtime_probe_performed")
                if isinstance(service_component, Mapping)
                else False
            ),
        }
        if not checks["services"]["runtime_probe_performed"]:
            blocking.append("service_runtime_not_probed")

        linked_reports, verification_summary = _verification_report_summary(
            root,
            candidate,
            candidate_inventory_rel=candidate_inventory_rel,
        )
        checks["verification_evidence"] = {
            **verification_summary,
            "reports": linked_reports,
        }
        if verification_summary["candidate_bound_report_count"] == 0:
            blocking.append("historical_verification_not_candidate_bound")

        eligible_assets = sum(
            1
            for asset in candidate.get("assets") or []
            if isinstance(asset, Mapping) and asset.get("release_eligible") is True
        )
        checks["release_eligibility"] = {
            "asset_count": len(candidate.get("assets") or []),
            "release_eligible_asset_count": eligible_assets,
        }
        if eligible_assets == 0:
            blocking.append("no_release_eligible_candidate_assets")

    formal_manifest_path = root / FORMAL_RELEASE_MANIFEST_REL
    manifest_validation: Mapping[str, Any] | None = None
    if not formal_manifest_path.is_file():
        blocking.append("formal_release_manifest_missing")
    else:
        manifest_payload, manifest_error = _read_json(formal_manifest_path)
        if manifest_error or not isinstance(manifest_payload, Mapping):
            blocking.append("formal_release_manifest_invalid")
            manifest_validation = {"ok": False, "errors": [manifest_error or "invalid"]}
        else:
            from matcurvs_patch.runtime.release_manifest import validate_release_manifest

            manifest_validation = validate_release_manifest(
                manifest_payload,
                root=root,
                verify_files=True,
                require_rollback=True,
                check_git=True,
            )
            if not manifest_validation.get("ok"):
                blocking.append("formal_release_manifest_invalid")
    checks["formal_release_manifest"] = {
        **_file_evidence(root, FORMAL_RELEASE_MANIFEST_REL),
        "validation": dict(manifest_validation) if manifest_validation else None,
    }

    blocking = list(dict.fromkeys(blocking))
    can_close = not blocking
    return {
        "gate_id": "current_release_audit",
        "title": "当前发布候选审计",
        "status": "verified" if can_close else "needs_review",
        "can_close_gate": can_close,
        "audited_at": generated_at,
        "verified_at": generated_at if can_close else None,
        "asset_version": asset_version,
        "evidence": [
            {
                    "path": candidate_inventory_rel.as_posix(),
                **inventory_evidence,
            },
            *_file_list_for_evidence(root, STAGE14_19_REPORT_RELS),
                *_file_list_for_evidence(
                    root,
                    _stage20_audit_rel_paths(candidate_inventory_rel),
                ),
            {
                "path": FORMAL_RELEASE_MANIFEST_REL.as_posix(),
                **_file_evidence(root, FORMAL_RELEASE_MANIFEST_REL),
            },
        ],
        "checks": checks,
        "blocking_findings": blocking,
        "failure_reasons": [FAILURE_TEXT.get(code, code) for code in blocking],
        "next_actions": _current_release_next_actions(blocking),
    }


def _file_list_for_evidence(
    root: Path, paths: Sequence[Path]
) -> list[dict[str, Any]]:
    return [_file_evidence(root, path) for path in paths]


def _current_release_next_actions(blocking: Sequence[str]) -> list[str]:
    actions: list[str] = []
    if any(
        code in blocking
        for code in (
            "candidate_inventory_missing",
            "candidate_inventory_invalid",
            "candidate_inventory_integrity_failed",
            "candidate_snapshot_dirty",
            "current_working_tree_dirty",
            "candidate_git_commit_mismatch",
            "source_snapshot_drift",
        )
    ):
        actions.append("整理并提交候选源码后，重新生成非正式候选清单。")
    if "required_model_fingerprints_incomplete" in blocking:
        actions.append("为全部必需模型生成并核对文件 SHA-256；目录型模型需要逐文件清单。")
    if any(
        code in blocking
        for code in (
            "required_data_manifests_incomplete",
            "data_access_not_authorized_for_release",
        )
    ):
        actions.append("完成数据内容摘要、数据 Manifest 与生产访问授权绑定。")
    if any(
        code in blocking
        for code in (
            "runtime_configuration_not_release_bound",
            "installed_environment_not_bound",
            "service_runtime_not_probed",
        )
    ):
        actions.append("记录实际运行配置、安装环境与候选服务实例指纹。")
    if "historical_verification_not_candidate_bound" in blocking:
        actions.append("在候选版本上重新执行并保存测试、E2E、Trace、故障注入和安全扫描结果。")
    if "formal_release_manifest_missing" in blocking:
        actions.append("全部强制门禁关闭并取得人工批准后，再创建正式 Release Manifest。")
    return actions


def _summary_value(
    mapping: Any,
    *keys: str,
    default: Any = None,
) -> Any:
    if not isinstance(mapping, Mapping):
        return default
    for key in keys:
        if key in mapping:
            return mapping[key]
    return default


def _discover_independent_holdout_artifacts(root: Path) -> dict[str, list[str]]:
    manifests: set[str] = set()
    reports: set[str] = set()
    search_roots = (root / "data" / "governance", root / "data" / "reports" / "stage20")
    for base in search_roots:
        if not base.is_dir():
            continue
        for path in base.rglob("*.json"):
            relative = path.relative_to(root).as_posix()
            if "stage8_gate_closure" in Path(relative).parts:
                continue
            name = path.name.lower()
            if "evidence" not in name or "fusion" not in name:
                continue
            if "manifest" in name or "lock" in name:
                manifests.add(relative)
            if "evaluation" in name or "report" in name or "result" in name:
                reports.add(relative)
    return {
        "manifests": sorted(manifests),
        "reports": sorted(reports),
    }


def _validate_holdout_manifest(
    root: Path,
    relative: str,
) -> tuple[dict[str, Any], list[str]]:
    payload, error = _read_json(root / relative)
    blockers: list[str] = []
    checks: dict[str, Any] = {
        "path": relative,
        "loaded": isinstance(payload, Mapping),
        "error": error,
    }
    if not isinstance(payload, Mapping):
        return checks, ["independent_holdout_manifest_invalid"]

    dataset = payload.get("dataset") if isinstance(payload.get("dataset"), Mapping) else {}
    governance = (
        payload.get("governance")
        if isinstance(payload.get("governance"), Mapping)
        else {}
    )
    dataset_id = _summary_value(
        payload,
        "dataset_id",
        default=_summary_value(dataset, "id", "dataset_id"),
    )
    split = _summary_value(
        payload,
        "split",
        default=_summary_value(dataset, "split"),
    )
    locked = _summary_value(
        payload,
        "locked",
        "holdout_locked",
        default=_summary_value(dataset, "locked", "holdout_locked"),
    )
    tuning_allowed = _summary_value(
        payload,
        "tuning_allowed",
        default=_summary_value(dataset, "tuning_allowed"),
    )
    eligible = _summary_value(
        payload,
        "eligible_for_holdout_evaluation",
        default=governance.get("eligible_for_holdout_evaluation"),
    ) is True
    human_truth = bool(
        payload.get("human_ground_truth") is True
        or payload.get("label_origin") == "human_manual"
        or governance.get("human_ground_truth") is True
    )
    pseudo_labels_used = _summary_value(
        payload,
        "pseudo_labels_used",
        default=governance.get("pseudo_labels_used"),
    )
    paper_group_isolated = bool(
        payload.get("paper_group_isolation") is True
        or governance.get("paper_group_isolation") is True
        or payload.get("split_isolation_verified") is True
        or (
            payload.get("cross_split_paper_count") == 0
            and int(payload.get("paper_group_count") or 0) > 0
        )
    )
    authorization = str(
        _summary_value(
            payload,
            "authorization_status",
            "usage_status",
            default=governance.get("authorization_status"),
        )
        or ""
    ).lower()
    authorized = authorization in {
        "approved",
        "approved_for_release",
        "approved_for_holdout_evaluation",
        "cleared",
    }
    manifest_sha256 = str(
        _summary_value(
            payload,
            "manifest_sha256",
            default=_summary_value(dataset, "manifest_sha256"),
        )
        or ""
    ).lower()
    manifest_hash_valid = bool(SHA256_RE.fullmatch(manifest_sha256))
    sample_manifest_path = _summary_value(
        payload,
        "sample_manifest_path",
        "manifest_path",
        default=_summary_value(dataset, "manifest_path"),
    )
    sample_manifest_file_verified = False
    if isinstance(sample_manifest_path, str) and sample_manifest_path:
        try:
            sample_relative = _safe_project_relative(root, sample_manifest_path)
            sample_path = root / sample_relative
            sample_manifest_file_verified = bool(
                sample_path.is_file()
                and manifest_hash_valid
                and _sha256_file(sample_path) == manifest_sha256
            )
        except (OSError, Stage20GateClosureError):
            sample_manifest_file_verified = False

    if not dataset_id or str(dataset_id).startswith("matcurvs"):
        blockers.append("independent_holdout_dataset_invalid")
    if split != "holdout":
        blockers.append("independent_holdout_split_invalid")
    if locked is not True:
        blockers.append("independent_holdout_not_locked")
    if tuning_allowed is not False:
        blockers.append("independent_holdout_tuning_not_forbidden")
    if not eligible:
        blockers.append("independent_holdout_not_eligible")
    if not human_truth:
        blockers.append("human_ground_truth_not_bound")
    if pseudo_labels_used is not False:
        blockers.append("pseudo_labels_not_excluded")
    if not paper_group_isolated:
        blockers.append("paper_group_isolation_not_verified")
    if not authorized:
        blockers.append("independent_holdout_not_authorized")
    if not manifest_hash_valid or not sample_manifest_file_verified:
        blockers.append("independent_holdout_manifest_hash_not_verified")

    checks.update({
        "dataset_id": dataset_id,
        "split": split,
        "locked": locked,
        "tuning_allowed": tuning_allowed,
        "eligible_for_holdout_evaluation": eligible,
        "human_ground_truth": human_truth,
        "pseudo_labels_used": pseudo_labels_used,
        "paper_group_isolated": paper_group_isolated,
        "authorization_status": authorization or None,
        "manifest_sha256": manifest_sha256 or None,
        "sample_manifest_file_verified": sample_manifest_file_verified,
    })
    return checks, blockers


def _metrics_valid(metrics: Mapping[str, Any], task_spec: Mapping[str, Any]) -> list[str]:
    errors: list[str] = []
    required = set(task_spec.get("required_metrics") or [])
    missing = sorted(required - set(metrics))
    if missing:
        errors.append(f"required_metrics_missing:{','.join(missing)}")
    ranges = task_spec.get("metric_ranges") or {}
    for name, value in metrics.items():
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(float(value)):
            errors.append(f"metric_not_finite:{name}")
            continue
        spec = ranges.get(name) or {}
        minimum = spec.get("min")
        maximum = spec.get("max")
        if minimum is not None and float(value) < float(minimum):
            errors.append(f"metric_below_min:{name}")
        if maximum is not None and float(value) > float(maximum):
            errors.append(f"metric_above_max:{name}")
    return errors


def _validate_independent_holdout_report(
    root: Path,
    relative: str,
    manifest_checks: Mapping[str, Any],
    protocol: Mapping[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    payload, error = _read_json(root / relative)
    blockers: list[str] = []
    checks: dict[str, Any] = {
        "path": relative,
        "loaded": isinstance(payload, Mapping),
        "error": error,
    }
    if not isinstance(payload, Mapping):
        return checks, ["independent_holdout_evaluation_report_invalid"]

    if payload.get("schema_version") != protocol.get("report_schema_version"):
        blockers.append("evaluation_report_schema_mismatch")
    dataset = payload.get("dataset") if isinstance(payload.get("dataset"), Mapping) else {}
    dataset_id = dataset.get("id")
    dataset_version = dataset.get("version")
    if dataset_id != manifest_checks.get("dataset_id"):
        blockers.append("evaluation_dataset_id_mismatch")
    if not isinstance(dataset_version, str) or not dataset_version.strip():
        blockers.append("evaluation_dataset_version_missing")
    if dataset.get("split") != "holdout":
        blockers.append("evaluation_split_not_holdout")
    if dataset.get("locked") is not True:
        blockers.append("evaluation_holdout_not_locked")
    if dataset.get("tuning_allowed") is not False:
        blockers.append("evaluation_tuning_not_forbidden")
    if dataset.get("manifest_sha256") != manifest_checks.get("manifest_sha256"):
        blockers.append("evaluation_manifest_hash_mismatch")
    counts = dataset.get("counts") if isinstance(dataset.get("counts"), Mapping) else {}
    if not isinstance(counts.get("panels"), int) or counts.get("panels", 0) <= 0:
        blockers.append("evaluation_holdout_panels_missing")

    tasks = payload.get("tasks") if isinstance(payload.get("tasks"), Mapping) else {}
    task = tasks.get("evidence_fusion") if isinstance(tasks, Mapping) else None
    if not isinstance(task, Mapping):
        blockers.append("evidence_fusion_task_missing")
        task = {}
    if task.get("status") != "evaluated":
        blockers.append("evidence_fusion_not_evaluated")
    metrics = task.get("metrics") if isinstance(task.get("metrics"), Mapping) else {}
    protocol_tasks = protocol.get("tasks") if isinstance(protocol.get("tasks"), Mapping) else {}
    task_spec = protocol_tasks.get("evidence_fusion") or {}
    for issue in _metrics_valid(metrics, task_spec):
        blockers.append(f"evaluation_{issue}")

    sample_predictions = payload.get("sample_predictions") or task.get("sample_predictions")
    sample_evidence_ok = isinstance(sample_predictions, list) and bool(sample_predictions)
    if not sample_evidence_ok:
        provenance_for_predictions = (
            payload.get("provenance")
            if isinstance(payload.get("provenance"), Mapping)
            else {}
        )
        predictions_path = (
            payload.get("sample_predictions_path")
            or task.get("sample_predictions_path")
            or provenance_for_predictions.get("sample_predictions_path")
        )
        if isinstance(predictions_path, str) and predictions_path:
            try:
                predictions_relative = _safe_project_relative(root, predictions_path)
                sample_evidence_ok = bool(
                    (root / predictions_relative).is_file()
                    and (root / predictions_relative).stat().st_size > 0
                )
            except (OSError, Stage20GateClosureError):
                sample_evidence_ok = False
    if not sample_evidence_ok:
        blockers.append("sample_level_predictions_missing")

    provenance = payload.get("provenance") if isinstance(payload.get("provenance"), Mapping) else {}
    if not str(provenance.get("command") or "").strip():
        blockers.append("evaluation_command_missing")
    generated_at = provenance.get("generated_at")
    if not isinstance(generated_at, str) or not generated_at.strip():
        blockers.append("evaluation_time_missing")
    checks.update({
        "dataset_id": dataset_id,
        "dataset_version": dataset_version,
        "panel_count": counts.get("panels"),
        "task_status": task.get("status"),
        "metrics": dict(metrics),
        "sample_level_evidence_present": sample_evidence_ok,
        "generated_at": generated_at,
    })
    return checks, blockers


def _assess_evidence_fusion_gate(
    root: Path,
    *,
    generated_at: str,
    independent_holdout_manifest: str | Path | None,
    independent_holdout_report: str | Path | None,
) -> dict[str, Any]:
    stage8_evidence = _file_evidence(root, STAGE8_EVIDENCE_FUSION_REL)
    stage8_payload, stage8_error = _read_json(root / STAGE8_EVIDENCE_FUSION_REL)
    availability_evidence = _file_evidence(root, EVIDENCE_FUSION_AVAILABILITY_REL)
    availability_payload, availability_error = _read_json(
        root / EVIDENCE_FUSION_AVAILABILITY_REL
    )
    starry_evidence = _file_evidence(root, STARRYDATA2_CANDIDATE_SET_REL)
    starry_payload, starry_error = _read_json(root / STARRYDATA2_CANDIDATE_SET_REL)
    protocol_payload, protocol_error = _read_json(root / EVALUATION_PROTOCOL_REL)

    stage8_summary: dict[str, Any] = {
        "status": stage8_payload.get("status") if isinstance(stage8_payload, Mapping) else None,
        "ok": stage8_payload.get("ok") if isinstance(stage8_payload, Mapping) else None,
        "eligible_for_holdout_evaluation": stage8_payload.get("eligible_for_holdout_evaluation")
        if isinstance(stage8_payload, Mapping)
        else None,
        "decision": stage8_payload.get("decision") if isinstance(stage8_payload, Mapping) else None,
        "blocking_findings": list(stage8_payload.get("blocking_findings") or [])
        if isinstance(stage8_payload, Mapping)
        else [],
        "load_error": stage8_error,
    }
    availability_summary: dict[str, Any] = {
        "dataset": {},
        "availability": {},
        "audit": {},
        "load_error": availability_error,
    }
    if isinstance(availability_payload, Mapping):
        dataset = availability_payload.get("dataset")
        availability = availability_payload.get("availability")
        provenance = availability_payload.get("provenance")
        audit = provenance.get("candidate_dataset_audit") if isinstance(provenance, Mapping) else {}
        availability_summary["dataset"] = {
            "id": dataset.get("id") if isinstance(dataset, Mapping) else None,
            "version": dataset.get("version") if isinstance(dataset, Mapping) else None,
            "holdout_count": (dataset.get("counts") or {}).get("panels")
            if isinstance(dataset, Mapping) and isinstance(dataset.get("counts"), Mapping)
            else None,
            "manifest_sha256": dataset.get("manifest_sha256")
            if isinstance(dataset, Mapping)
            else None,
        }
        availability_summary["availability"] = dict(availability) if isinstance(availability, Mapping) else {}
        availability_summary["audit"] = {
            "eligible_for_training": audit.get("eligible_for_training")
            if isinstance(audit, Mapping)
            else None,
            "eligible_for_holdout_evaluation": audit.get("eligible_for_holdout_evaluation")
            if isinstance(audit, Mapping)
            else None,
            "decision": audit.get("decision") if isinstance(audit, Mapping) else None,
            "holdout_coverage": ((audit.get("coverage_by_split") or {}).get("holdout"))
            if isinstance(audit, Mapping) and isinstance(audit.get("coverage_by_split"), Mapping)
            else {},
        }

    starry_summary: dict[str, Any] = {
        "image_level_evaluation_ready": None,
        "evaluation_role": None,
        "label_review_status": None,
        "selected_candidates": None,
        "selected_paper_groups": None,
        "source_dataset_id": None,
        "usage_boundary": None,
        "load_error": starry_error,
    }
    if isinstance(starry_payload, Mapping):
        candidate_set = starry_payload.get("candidate_set")
        source = starry_payload.get("source")
        starry_summary.update({
            "image_level_evaluation_ready": candidate_set.get("image_level_evaluation_ready")
            if isinstance(candidate_set, Mapping)
            else None,
            "evaluation_role": candidate_set.get("evaluation_role")
            if isinstance(candidate_set, Mapping)
            else None,
            "label_review_status": candidate_set.get("label_review_status")
            if isinstance(candidate_set, Mapping)
            else None,
            "selected_candidates": candidate_set.get("selected_candidates")
            if isinstance(candidate_set, Mapping)
            else None,
            "selected_paper_groups": candidate_set.get("selected_paper_groups")
            if isinstance(candidate_set, Mapping)
            else None,
            "source_dataset_id": source.get("dataset_id")
            if isinstance(source, Mapping)
            else None,
            "usage_boundary": starry_payload.get("usage_boundary"),
        })

    explicit_manifest_rel: str | None = None
    explicit_report_rel: str | None = None
    if independent_holdout_manifest is not None:
        explicit_manifest_rel = _safe_project_relative(
            root, independent_holdout_manifest
        ).as_posix()
    if independent_holdout_report is not None:
        explicit_report_rel = _safe_project_relative(
            root, independent_holdout_report
        ).as_posix()
    discovered = _discover_independent_holdout_artifacts(root)
    manifest_rel = explicit_manifest_rel or (
        discovered["manifests"][0] if discovered["manifests"] else None
    )
    report_rel = explicit_report_rel or (
        discovered["reports"][0] if discovered["reports"] else None
    )

    blocking: list[str] = []
    independent_manifest_checks: dict[str, Any] | None = None
    independent_report_checks: dict[str, Any] | None = None
    independent_verified = False
    manifest_blockers: list[str] = []
    report_blockers: list[str] = []
    if manifest_rel is None:
        blocking.append("independent_holdout_manifest_missing")
    else:
        independent_manifest_checks, manifest_blockers = _validate_holdout_manifest(
            root, manifest_rel
        )
        blocking.extend(manifest_blockers)
    if report_rel is None:
        blocking.append("independent_holdout_evaluation_report_missing")
    elif not isinstance(protocol_payload, Mapping) or protocol_error:
        blocking.append("evaluation_protocol_missing_or_invalid")
    elif independent_manifest_checks is not None:
        independent_report_checks, report_blockers = _validate_independent_holdout_report(
            root, report_rel, independent_manifest_checks, protocol_payload
        )
        blocking.extend(report_blockers)
        independent_verified = not manifest_blockers and not report_blockers

    if independent_verified:
        blocking = [
            code
            for code in blocking
            if code
            not in {
                "independent_holdout_manifest_missing",
                "independent_holdout_evaluation_report_missing",
            }
        ]

    if not independent_verified:
        if not (
            isinstance(stage8_payload, Mapping)
            and stage8_payload.get("status") == "verified"
            and stage8_payload.get("ok") is True
        ):
            blocking.append("stage8_evidence_fusion_report_not_verified")
        if not (
            isinstance(availability_payload, Mapping)
            and availability_summary.get("audit", {}).get(
                "eligible_for_holdout_evaluation"
            )
            is True
        ):
            blocking.append("matcurvs_candidate_not_holdout_eligible")
            holdout_coverage = availability_summary.get("audit", {}).get(
                "holdout_coverage"
            ) or {}
            if holdout_coverage.get("matched_panels", 0) == 0:
                blocking.append("independent_holdout_candidates_missing")
        if not (
            isinstance(starry_payload, Mapping)
            and starry_summary.get("image_level_evaluation_ready") is True
        ):
            blocking.append("starrydata2_numeric_curves_not_image_ground_truth")
        if independent_manifest_checks is None or not independent_manifest_checks.get(
            "human_ground_truth"
        ):
            blocking.append("human_ground_truth_not_bound")
        blocking.append("matcurvs_locked_holdout_cannot_substitute")

    blocking = list(dict.fromkeys(blocking))
    can_close = bool(independent_verified and not blocking)
    if independent_verified and not can_close:
        status = "needs_review"
    elif manifest_rel is None and report_rel is None:
        status = "requires_live_dataset"
    elif can_close:
        status = "verified"
    else:
        status = "needs_review"

    expected_verified_at = None
    if can_close and independent_report_checks is not None:
        expected_verified_at = independent_report_checks.get("generated_at")
    if can_close and not expected_verified_at:
        expected_verified_at = generated_at

    return {
        "gate_id": "evidence_fusion_live_holdout",
        "title": "Evidence Fusion 独立 Holdout",
        "status": status,
        "can_close_gate": can_close,
        "audited_at": generated_at,
        "verified_at": expected_verified_at,
        "asset_version": {
            "matcurvs_dataset_id": availability_summary.get("dataset", {}).get("id"),
            "matcurvs_dataset_version": availability_summary.get("dataset", {}).get("version"),
            "matcurvs_holdout_count": availability_summary.get("dataset", {}).get("holdout_count"),
            "matcurvs_manifest_sha256": availability_summary.get("dataset", {}).get("manifest_sha256"),
            "starrydata2_dataset_id": starry_summary.get("source_dataset_id"),
            "independent_holdout_manifest": manifest_rel,
            "independent_holdout_report": report_rel,
        },
        "evidence": [
            {"path": STAGE8_EVIDENCE_FUSION_REL.as_posix(), **stage8_evidence},
            {
                "path": EVIDENCE_FUSION_AVAILABILITY_REL.as_posix(),
                **availability_evidence,
            },
            {"path": STARRYDATA2_CANDIDATE_SET_REL.as_posix(), **starry_evidence},
            _file_evidence(root, EVALUATION_PROTOCOL_REL),
        ],
        "checks": {
            "stage8_report": stage8_summary,
            "matcurvs_availability": availability_summary,
            "starrydata2_candidate_set": starry_summary,
            "independent_holdout_manifest": independent_manifest_checks,
            "independent_holdout_evaluation": independent_report_checks,
            "matcurvs_locked_holdout_modified_or_used": False,
        },
        "blocking_findings": blocking,
        "failure_reasons": [FAILURE_TEXT.get(code, code) for code in blocking],
        "next_actions": _evidence_fusion_next_actions(),
    }


def _evidence_fusion_next_actions() -> list[str]:
    return [
        "建立与 MatCurvs Train、Validation 和锁定 Holdout 按论文组隔离的独立 Evidence Fusion 数据集。",
        "为独立数据集绑定人工真值、样本来源、数据授权和不可变 Manifest SHA-256。",
        "补齐 Train、Validation 和 Holdout 的候选覆盖，并将候选集绑定到治理摘要。",
        "在独立环境执行 Evidence Fusion 评测，保存逐样本预测、指标和评测命令。",
        "门禁关闭前继续保持生产链路使用确定性基线规则，不使用 MatCurvs 锁定 Holdout 或 Starrydata2 数值曲线替代图像级真值。",
    ]


def _discover_wp4_rollback_reports(root: Path) -> list[str]:
    reports: set[str] = set()
    for base in (root / "docs" / "release" / "stage20", root / "data" / "reports" / "stage20"):
        if not base.is_dir():
            continue
        for path in base.rglob("*.json"):
            relative = path.relative_to(root).as_posix()
            if "stage8_gate_closure" in Path(relative).parts:
                continue
            name = path.name.lower()
            if "rollback" in name and ("wp4" in name or "real" in name):
                reports.add(relative)
    return sorted(reports)


def _validate_wp4_rollback_report(
    root: Path,
    relative: str,
) -> tuple[dict[str, Any], list[str]]:
    payload, error = _read_json(root / relative)
    blockers: list[str] = []
    checks: dict[str, Any] = {
        "path": relative,
        "loaded": isinstance(payload, Mapping),
        "error": error,
        "missing_sections": [],
    }
    if not isinstance(payload, Mapping):
        return checks, ["wp4_real_rollback_report_invalid"]

    if payload.get("status") not in {"verified", "passed"}:
        blockers.append("wp4_real_rollback_status_not_verified")
    if payload.get("actual_rollback_verified") is not True:
        blockers.append("wp4_actual_rollback_not_verified")
    if payload.get("fixture_only") is not False:
        blockers.append("wp4_report_is_fixture_or_unclassified")
    if payload.get("mode") == "plan_only":
        blockers.append("wp4_report_is_plan_only")
    if payload.get("production_state_modified") is not False:
        blockers.append("wp4_isolated_environment_boundary_not_verified")

    environment = payload.get("environment")
    isolated = bool(
        isinstance(environment, Mapping)
        and environment.get("isolated") is True
        and environment.get("production_modified") is not True
    )
    if not isolated:
        blockers.append("wp4_isolated_environment_missing")

    missing_sections: list[str] = []
    for section in REQUIRED_WP4_REAL_ROLLBACK_SECTIONS:
        value = payload.get(section)
        if not value:
            missing_sections.append(section)
    checks["missing_sections"] = missing_sections
    if missing_sections:
        blockers.append("wp4_real_rollback_evidence_incomplete")

    artifacts = payload.get("artifacts")
    artifact_roles = {"code", "model", "config", "data"}
    present_artifact_roles: set[str] = set()
    if isinstance(artifacts, Mapping):
        for role in artifact_roles:
            if artifacts.get(role):
                present_artifact_roles.add(role)
    missing_roles = sorted(artifact_roles - present_artifact_roles)
    checks["artifact_roles_present"] = sorted(present_artifact_roles)
    checks["artifact_roles_missing"] = missing_roles
    if missing_roles:
        blockers.append("wp4_version_fingerprints_incomplete")

    health_checks = payload.get("health_checks")
    if isinstance(health_checks, Mapping):
        health_ok = bool(
            health_checks.get("passed") is True
            or health_checks.get("ok") is True
            or (
                health_checks.get("failed_count") == 0
                and int(health_checks.get("check_count") or 0) > 0
            )
        )
    else:
        health_ok = bool(health_checks is True)
    checks["health_checks_passed"] = health_ok
    if not health_ok:
        blockers.append("wp4_post_rollback_health_not_verified")

    trace_ids = payload.get("trace_ids") or payload.get("trace_id")
    traces_present = bool(trace_ids)
    checks["trace_present"] = traces_present
    if not traces_present:
        blockers.append("wp4_trace_reference_missing")

    blockers = list(dict.fromkeys(blockers))
    checks["verified"] = not blockers
    return checks, blockers


def _assess_rollback_gate(
    root: Path,
    *,
    generated_at: str,
    wp4_rollback_report: str | Path | None,
    candidate_inventory_rel: Path = CANDIDATE_INVENTORY_REL,
) -> dict[str, Any]:
    stage8_evidence = _file_evidence(root, STAGE8_ROLLBACK_REL)
    stage8_payload, stage8_error = _read_json(root / STAGE8_ROLLBACK_REL)
    stage19_evidence = _file_evidence(root, STAGE19_ROLLBACK_READINESS_REL)
    stage19_payload, stage19_error = _read_json(root / STAGE19_ROLLBACK_READINESS_REL)
    candidate_inventory_payload, candidate_error = _read_json(
        root / candidate_inventory_rel
    )
    candidate_rollback = {}
    if isinstance(candidate_inventory_payload, Mapping):
        components = candidate_inventory_payload.get("components")
        if isinstance(components, Mapping) and isinstance(components.get("rollback"), Mapping):
            candidate_rollback = dict(components["rollback"])

    explicit_rel = (
        _safe_project_relative(root, wp4_rollback_report).as_posix()
        if wp4_rollback_report is not None
        else None
    )
    discovered = _discover_wp4_rollback_reports(root)
    wp4_rel = explicit_rel or (discovered[0] if discovered else None)

    blocking: list[str] = []
    wp4_checks: dict[str, Any] | None = None
    wp4_verified = False
    if wp4_rel is None:
        blocking.append("wp4_real_rollback_report_missing")
    else:
        wp4_checks, wp4_blockers = _validate_wp4_rollback_report(root, wp4_rel)
        blocking.extend(wp4_blockers)
        wp4_verified = not wp4_blockers

    formal_manifest_exists = (root / FORMAL_RELEASE_MANIFEST_REL).is_file()
    if not formal_manifest_exists:
        blocking.append("formal_release_manifest_missing")

    previous_release = (
        stage19_payload.get("previous_stable_release")
        if isinstance(stage19_payload, Mapping)
        else None
    )
    if not previous_release:
        blocking.append("previous_stable_release_missing")

    actual_rollback_verified = bool(
        wp4_verified
        and formal_manifest_exists
        and previous_release
        and wp4_checks is not None
        and wp4_checks.get("verified") is True
    )
    if not actual_rollback_verified:
        blocking.append("real_rollback_not_verified")

    fixture_only = bool(
        isinstance(stage19_payload, Mapping)
        and stage19_payload.get("fixture_only") is True
    )
    if fixture_only:
        blocking.append("stage19_fixture_is_not_real_rollback")

    production_authorized = bool(
        isinstance(stage19_payload, Mapping)
        and stage19_payload.get("production_rollback_authorized") is True
    )
    blocking = list(dict.fromkeys(blocking))
    can_close = not blocking
    stage19_summary = {
        "status": stage19_payload.get("status") if isinstance(stage19_payload, Mapping) else None,
        "actual_rollback_verified": stage19_payload.get("actual_rollback_verified")
        if isinstance(stage19_payload, Mapping)
        else None,
        "fixture_only": fixture_only,
        "previous_stable_release": previous_release,
        "blockers": list(stage19_payload.get("blockers") or [])
        if isinstance(stage19_payload, Mapping)
        else [],
        "load_error": stage19_error,
    }
    stage8_summary = {
        "status": stage8_payload.get("status") if isinstance(stage8_payload, Mapping) else None,
        "ok": stage8_payload.get("ok") if isinstance(stage8_payload, Mapping) else None,
        "reason": stage8_payload.get("reason") if isinstance(stage8_payload, Mapping) else None,
        "mode": stage8_payload.get("mode") if isinstance(stage8_payload, Mapping) else None,
        "load_error": stage8_error,
    }
    return {
        "gate_id": "rollback_validation",
        "title": "真实版本回滚验证",
        "status": "verified" if can_close else "needs_review",
        "can_close_gate": can_close,
        "audited_at": generated_at,
        "verified_at": generated_at if can_close else None,
        "asset_version": {
            "candidate_id": candidate_inventory_payload.get("candidate_id")
            if isinstance(candidate_inventory_payload, Mapping)
            else None,
            "candidate_digest": candidate_inventory_payload.get("candidate_digest")
            if isinstance(candidate_inventory_payload, Mapping)
            else None,
            "current_git_commit": _git_state(root).get("head"),
            "formal_release_manifest": FORMAL_RELEASE_MANIFEST_REL.as_posix()
            if formal_manifest_exists
            else None,
            "previous_stable_release": previous_release,
            "wp4_real_rollback_report": wp4_rel,
        },
        "evidence": [
            {"path": STAGE8_ROLLBACK_REL.as_posix(), **stage8_evidence},
            {"path": STAGE19_ROLLBACK_READINESS_REL.as_posix(), **stage19_evidence},
            {
                "path": candidate_inventory_rel.as_posix(),
                **_file_evidence(root, candidate_inventory_rel),
            },
            {
                "path": FORMAL_RELEASE_MANIFEST_REL.as_posix(),
                **_file_evidence(root, FORMAL_RELEASE_MANIFEST_REL),
            },
        ],
        "checks": {
            "stage8_rollback_report": stage8_summary,
            "stage19_rollback_readiness": stage19_summary,
            "candidate_rollback_component": candidate_rollback,
            "candidate_inventory_load_error": candidate_error,
            "wp4_real_rollback_report": wp4_checks,
            "actual_rollback_verified": actual_rollback_verified,
            "production_rollback_authorized": production_authorized,
            "required_real_rollback_sections": list(
                REQUIRED_WP4_REAL_ROLLBACK_SECTIONS
            ),
        },
        "blocking_findings": blocking,
        "failure_reasons": [FAILURE_TEXT.get(code, code) for code in blocking],
        "next_actions": [
            "识别可追溯的上一稳定版本及其 Git Commit、模型 SHA-256、配置和数据 Manifest。",
            "在独立目录、独立端口和隔离数据环境部署当前候选版本。",
            "执行版本切换、回滚、恢复和 API/MCP 健康检查，保存部署日志、切换日志、Trace ID 和最终版本指纹。",
            "生产回滚必须单独授权；未授权时只允许隔离环境验证。",
        ],
    }


def _render_current_release_markdown(gate: Mapping[str, Any]) -> str:
    version = gate.get("asset_version") or {}
    checks = gate.get("checks") or {}
    source = checks.get("source_fingerprint") or {}
    models = checks.get("model_fingerprints") or {}
    data = checks.get("data_manifests") or {}
    runtime = checks.get("runtime_and_dependencies") or {}
    verification = checks.get("verification_evidence") or {}
    git = checks.get("git") or {}
    current_git = git.get("current") or {}
    lines = [
        "# WP3 · current_release_audit",
        "",
        f"- 结论：`{gate.get('status')}`，可关闭：`{str(gate.get('can_close_gate')).lower()}`。",
        f"- 审计时间：`{gate.get('audited_at')}`。",
        f"- 验证时间：{_md_value(gate.get('verified_at'))}。",
        f"- 候选 ID：{_md_value(version.get('candidate_id'))}。",
        f"- 候选摘要：{_md_value(version.get('candidate_digest'))}。",
        f"- Git Commit：{_md_value(version.get('git_commit'))}；当前 HEAD：{_md_value(version.get('current_git_commit'))}。",
        f"- 源码 Manifest：{_md_value(version.get('source_manifest_digest'))}。",
        "",
        "## 核对结果",
        "",
        "| 项目 | 结果 | 说明 |",
        "|---|---|---|",
        f"| WP2 候选清单 | {'通过' if (checks.get('candidate_inventory') or {}).get('valid') else '未通过'} | 结构、摘要和候选内文件指纹校验 |",
        f"| 工作树 | {'干净' if current_git.get('working_tree_clean') else '不干净'} | 变更条目 {current_git.get('status_entry_count', 0)} 个 |",
        f"| 源码一致性 | {'一致' if source.get('matches_candidate') else '不一致'} | 变更 {source.get('changed_file_count', 0)}、新增 {source.get('added_file_count', 0)}、删除 {source.get('removed_file_count', 0)}、未验证 {source.get('unverified_candidate_file_count', 0)} |",
        f"| 必需模型指纹 | {models.get('verified_fingerprint_count', 0)}/{models.get('count', 0)} | 仅统计完成 SHA-256 绑定的模型资产 |",
        f"| 必需数据指纹 | {data.get('verified_fingerprint_count', 0)}/{data.get('count', 0)} | 数据 Manifest 指纹完成 {data.get('manifest_verified_count', 0)}/{data.get('manifest_count', 0)} |",
        f"| 运行配置 | {'已绑定' if not runtime.get('local_runtime_config_excluded') else '未完整绑定'} | 实际运行配置是否纳入候选 |",
        f"| 安装环境 | {'已绑定' if runtime.get('installed_environment_bound') else '未绑定'} | 依赖清单已记录，实际包版本快照未纳入候选 |",
        f"| 候选绑定验证证据 | {verification.get('candidate_bound_report_count', 0)}/{verification.get('linked_report_count', 0)} | Stage 14–20 报告与当前候选的绑定数量 |",
        "",
        "## 阻断项",
        "",
    ]
    reasons = gate.get("failure_reasons") or []
    if reasons:
        lines.extend(f"- {item}" for item in reasons)
    else:
        lines.append("- 无。")
    lines.extend(["", "## 关闭条件", ""])
    actions = gate.get("next_actions") or []
    lines.extend(f"- {item}" for item in actions) if actions else lines.append("- 无。")
    lines.append("")
    return "\n".join(lines)


def _render_evidence_fusion_markdown(gate: Mapping[str, Any]) -> str:
    checks = gate.get("checks") or {}
    stage8 = checks.get("stage8_report") or {}
    availability = checks.get("matcurvs_availability") or {}
    audit = availability.get("audit") or {}
    holdout = audit.get("holdout_coverage") or {}
    starry = checks.get("starrydata2_candidate_set") or {}
    version = gate.get("asset_version") or {}
    lines = [
        "# WP3 · evidence_fusion_live_holdout",
        "",
        f"- 结论：`{gate.get('status')}`，可关闭：`{str(gate.get('can_close_gate')).lower()}`。",
        f"- 审计时间：`{gate.get('audited_at')}`。",
        f"- 验证时间：{_md_value(gate.get('verified_at'))}。",
        f"- MatCurvs 数据集：{_md_value(version.get('matcurvs_dataset_id'))} / {_md_value(version.get('matcurvs_dataset_version'))}，Holdout 面板 {_md_value(version.get('matcurvs_holdout_count'))} 个。",
        f"- 独立 Holdout Manifest：{_md_value(version.get('independent_holdout_manifest'))}。",
        f"- 独立 Holdout 评测报告：{_md_value(version.get('independent_holdout_report'))}。",
        "",
        "## 现有证据",
        "",
        f"- Stage 8 门禁状态：{_md_value(stage8.get('status'))}，决策：{_md_value(stage8.get('decision'))}。",
        f"- MatCurvs L1 候选准入：训练 {_md_value(audit.get('eligible_for_training'))}，Holdout {_md_value(audit.get('eligible_for_holdout_evaluation'))}。",
        f"- MatCurvs Holdout 候选覆盖：{holdout.get('matched_panels', 0)}/{holdout.get('expected_panels', 0)}。",
        f"- Starrydata2 候选集：角色 {_md_value(starry.get('evaluation_role'))}，图像级评测就绪 {_md_value(starry.get('image_level_evaluation_ready'))}，标签状态 {_md_value(starry.get('label_review_status'))}。",
        "",
        "## 判定",
        "",
        "- 当前不存在满足 Stage 8 定义的独立 Evidence Fusion 人工真值 Holdout。",
        "- MatCurvs L1 的锁定 Holdout 继续保持锁定，不用于关闭本门禁。",
        "- Starrydata2 当前只提供数值曲线候选，不提供图像级 Ground Truth。",
        "- 生产链路继续使用确定性证据规则，不启用未获准的 Evidence Fusion 排序器。",
        "",
        "## 阻断项",
        "",
    ]
    lines.extend(f"- {item}" for item in gate.get("failure_reasons") or [])
    lines.extend(["", "## 下一步", ""])
    lines.extend(f"- {item}" for item in gate.get("next_actions") or [])
    lines.append("")
    return "\n".join(lines)


def _render_rollback_markdown(gate: Mapping[str, Any]) -> str:
    checks = gate.get("checks") or {}
    stage19 = checks.get("stage19_rollback_readiness") or {}
    wp4 = checks.get("wp4_real_rollback_report") or {}
    version = gate.get("asset_version") or {}
    lines = [
        "# WP3 · rollback_validation",
        "",
        f"- 结论：`{gate.get('status')}`，可关闭：`{str(gate.get('can_close_gate')).lower()}`。",
        f"- 审计时间：`{gate.get('audited_at')}`。",
        f"- 验证时间：{_md_value(gate.get('verified_at'))}。",
        f"- 当前候选：{_md_value(version.get('candidate_id'))} / {_md_value(version.get('candidate_digest'))}。",
        f"- 上一稳定版本：{_md_value(version.get('previous_stable_release'))}。",
        f"- WP4 真实回滚报告：{_md_value(version.get('wp4_real_rollback_report'))}。",
        "",
        "## 当前证据",
        "",
        f"- Stage 8 回滚状态：{_md_value((checks.get('stage8_rollback_report') or {}).get('status'))}。",
        f"- Stage 19 回滚审计状态：{_md_value(stage19.get('status'))}，实际回滚已验证：{_md_value(stage19.get('actual_rollback_verified'))}。",
        f"- Stage 19 夹具性质：fixture_only={_md_value(stage19.get('fixture_only'))}，不能作为真实版本切换证据。",
        (
            f"- WP4 报告缺失字段：{', '.join(wp4.get('missing_sections') or []) or '无'}。"
            if wp4
            else "- WP4 报告缺失字段：未提供 WP4 报告。"
        ),
        "",
        "## 阻断项",
        "",
    ]
    lines.extend(f"- {item}" for item in gate.get("failure_reasons") or [])
    lines.extend(["", "## 关闭条件", ""])
    lines.extend(f"- {item}" for item in gate.get("next_actions") or [])
    lines.append("")
    return "\n".join(lines)


def _md_value(value: Any) -> str:
    if value is None:
        return "未提供"
    if value is True:
        return "是"
    if value is False:
        return "否"
    if isinstance(value, str):
        return f"`{value}`" if value else "未提供"
    return f"`{value}`"


def build_stage8_gate_closure_report(
    project_root: str | Path,
    *,
    independent_holdout_manifest: str | Path | None = None,
    independent_holdout_report: str | Path | None = None,
    wp4_rollback_report: str | Path | None = None,
    candidate_inventory_rel: str | Path | None = None,
) -> dict[str, Any]:
    """Build the WP3 audit report without changing repository inputs."""
    root = Path(project_root).expanduser().resolve()
    if not root.is_dir():
        raise Stage20GateClosureError("project_root_missing")
    generated_at = _utc_now()
    candidate_rel = _candidate_inventory_path(candidate_inventory_rel)
    current_release = _assess_current_release_gate(
        root,
        generated_at=generated_at,
        candidate_inventory_rel=candidate_rel,
    )
    evidence_fusion = _assess_evidence_fusion_gate(
        root,
        generated_at=generated_at,
        independent_holdout_manifest=independent_holdout_manifest,
        independent_holdout_report=independent_holdout_report,
    )
    rollback = _assess_rollback_gate(
        root,
        generated_at=generated_at,
        wp4_rollback_report=wp4_rollback_report,
        candidate_inventory_rel=candidate_rel,
    )
    gates = {
        "current_release_audit": current_release,
        "evidence_fusion_live_holdout": evidence_fusion,
        "rollback_validation": rollback,
    }
    statuses = Counter(gate["status"] for gate in gates.values())
    open_gate_ids = [
        gate_id for gate_id, gate in gates.items() if gate.get("can_close_gate") is not True
    ]
    release_ready = not open_gate_ids
    candidate_payload, _ = _read_json(root / candidate_rel)
    candidate = {}
    if isinstance(candidate_payload, Mapping):
        candidate = {
            "candidate_id": candidate_payload.get("candidate_id"),
            "candidate_digest": candidate_payload.get("candidate_digest"),
            "candidate_kind": candidate_payload.get("candidate_kind"),
            "official": candidate_payload.get("official"),
            "release_manifest": candidate_payload.get("release_manifest"),
            "git": candidate_payload.get("git"),
        }
    report: dict[str, Any] = {
        "schema_version": CLOSURE_SCHEMA,
        "status": (
            "wp3_gate_audit_complete_all_gates_verified"
            if release_ready
            else "wp3_gate_audit_complete_release_blocked"
        ),
        "ok": True,
        "wp3_completed": True,
        "release_ready": release_ready,
        "stage8_release_ready": release_ready,
        "generated_at": generated_at,
        "verification_time": generated_at,
        "candidate": candidate,
        "summary": {
            "gate_count": len(gates),
            "verified_gate_count": sum(
                gate.get("can_close_gate") is True for gate in gates.values()
            ),
            "open_gate_count": len(open_gate_ids),
            "open_gate_ids": open_gate_ids,
            "gate_status_counts": dict(sorted(statuses.items())),
            "release_ready": release_ready,
        },
        "gates": gates,
        "boundaries": {
            "historical_reports_modified": False,
            "formal_release_manifest_created": False,
            "matcurvs_train_validation_holdout_modified": False,
            "holdout_executed": False,
            "training_started": False,
            "production_models_modified": False,
            "production_services_modified": False,
            "git_write_performed": False,
        },
    }
    report["audit_digest"] = _canonical_digest({
        "candidate": report["candidate"],
        "gates": {
            key: {
                "status": value.get("status"),
                "asset_version": value.get("asset_version"),
                "blocking_findings": value.get("blocking_findings"),
                "evidence": value.get("evidence"),
            }
            for key, value in report["gates"].items()
        },
    })
    return report


def validate_stage8_gate_closure_report(
    report: Mapping[str, Any],
    *,
    root: str | Path | None = None,
) -> dict[str, Any]:
    """Validate the WP3 report structure, consistency and privacy boundary."""
    errors: list[str] = []
    if not isinstance(report, Mapping):
        return {
            "schema_version": CHECK_SCHEMA,
            "ok": False,
            "errors": ["report must be an object"],
            "warnings": [],
        }
    if report.get("schema_version") != CLOSURE_SCHEMA:
        errors.append(f"schema_version must equal {CLOSURE_SCHEMA}")
    if report.get("ok") is not True:
        errors.append("ok must be true when the audit completed")
    if report.get("wp3_completed") is not True:
        errors.append("wp3_completed must be true")
    if not isinstance(report.get("release_ready"), bool):
        errors.append("release_ready must be boolean")
    gates = report.get("gates")
    if not isinstance(gates, Mapping):
        errors.append("gates must be an object")
        gates = {}
    if set(gates) != set(GATE_IDS):
        errors.append(f"gates must contain exactly {list(GATE_IDS)}")
    for gate_id in GATE_IDS:
        gate = gates.get(gate_id)
        if not isinstance(gate, Mapping):
            errors.append(f"gates.{gate_id} must be an object")
            continue
        for field in (
            "status",
            "can_close_gate",
            "audited_at",
            "verified_at",
            "asset_version",
            "evidence",
            "checks",
            "blocking_findings",
            "failure_reasons",
        ):
            if field not in gate:
                errors.append(f"gates.{gate_id}.{field} is required")
        if gate.get("can_close_gate") is True:
            if gate.get("status") != "verified":
                errors.append(f"gates.{gate_id} can only close when status is verified")
            if not gate.get("verified_at"):
                errors.append(f"gates.{gate_id}.verified_at is required when closed")
            if gate.get("blocking_findings"):
                errors.append(f"gates.{gate_id} cannot close with blocking findings")
            if not gate.get("evidence"):
                errors.append(f"gates.{gate_id}.evidence must not be empty")
        elif gate.get("status") == "verified":
            errors.append(f"gates.{gate_id} cannot be verified while can_close_gate is false")
        if not isinstance(gate.get("blocking_findings"), list):
            errors.append(f"gates.{gate_id}.blocking_findings must be a list")
        if not isinstance(gate.get("failure_reasons"), list):
            errors.append(f"gates.{gate_id}.failure_reasons must be a list")

    summary = report.get("summary")
    if not isinstance(summary, Mapping):
        errors.append("summary must be an object")
    else:
        verified_count = sum(
            1
            for gate in gates.values()
            if isinstance(gate, Mapping) and gate.get("can_close_gate") is True
        )
        open_gate_ids = [
            gate_id
            for gate_id, gate in gates.items()
            if isinstance(gate, Mapping) and gate.get("can_close_gate") is not True
        ]
        if summary.get("gate_count") != len(GATE_IDS):
            errors.append(f"summary.gate_count must equal {len(GATE_IDS)}")
        if summary.get("verified_gate_count") != verified_count:
            errors.append("summary.verified_gate_count does not match gates")
        if summary.get("open_gate_count") != len(open_gate_ids):
            errors.append("summary.open_gate_count does not match gates")
        if summary.get("open_gate_ids") != open_gate_ids:
            errors.append("summary.open_gate_ids does not match gates")
        expected_release_ready = verified_count == len(GATE_IDS)
        if report.get("release_ready") != expected_release_ready:
            errors.append("release_ready must equal whether all three gates are closed")
        if report.get("stage8_release_ready") != expected_release_ready:
            errors.append("stage8_release_ready must match release_ready")

    if root is not None:
        root_text = str(Path(root).expanduser().resolve())
        serialized = json.dumps(report, ensure_ascii=False, sort_keys=True)
        if root_text in serialized:
            errors.append("report contains an absolute project path")
    return {
        "schema_version": CHECK_SCHEMA,
        "ok": not errors,
        "errors": errors,
        "warnings": [],
        "gate_count": len(gates),
        "verified_gate_count": sum(
            1
            for gate in gates.values()
            if isinstance(gate, Mapping) and gate.get("can_close_gate") is True
        ),
    }


def _serialize_json(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def _write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _output_label(root: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(root).as_posix()
    except ValueError as exc:
        raise Stage20GateClosureError("output_outside_project_root") from exc


def run_stage20_wp3_audit(
    project_root: str | Path,
    *,
    output_dir: str | Path | None = None,
    overwrite: bool = False,
    independent_holdout_manifest: str | Path | None = None,
    independent_holdout_report: str | Path | None = None,
    wp4_rollback_report: str | Path | None = None,
    candidate_inventory_rel: str | Path | None = None,
) -> dict[str, Any]:
    """Run WP3 and write only the four gate-closure deliverables."""
    root = Path(project_root).expanduser().resolve()
    destination = (
        Path(output_dir).expanduser().resolve()
        if output_dir is not None
        else root / DEFAULT_OUTPUT_DIR_REL
    )
    try:
        destination.relative_to(root)
    except ValueError as exc:
        raise Stage20GateClosureError("output_outside_project_root") from exc
    output_paths = {
        "current_release_audit": destination / CURRENT_RELEASE_REPORT_NAME,
        "evidence_fusion_live_holdout": destination / EVIDENCE_FUSION_REPORT_NAME,
        "rollback_validation": destination / ROLLBACK_REPORT_NAME,
        "stage8_gate_closure": destination / REPORT_NAME,
    }
    existing = [path for path in output_paths.values() if path.exists()]
    if existing and not overwrite:
        raise Stage20GateClosureError(
            f"stage20_wp3_output_exists:{existing[0].name}"
        )

    report = build_stage8_gate_closure_report(
        root,
        independent_holdout_manifest=independent_holdout_manifest,
        independent_holdout_report=independent_holdout_report,
        wp4_rollback_report=wp4_rollback_report,
        candidate_inventory_rel=candidate_inventory_rel,
    )
    report["outputs"] = {
        name: _output_label(root, path) for name, path in output_paths.items()
    }
    check = validate_stage8_gate_closure_report(report, root=root)
    if not check.get("ok"):
        raise Stage20GateClosureError(
            "stage20_wp3_report_invalid:" + "; ".join(check.get("errors") or [])
        )

    _write_text(
        output_paths["current_release_audit"],
        _render_current_release_markdown(report["gates"]["current_release_audit"]),
    )
    _write_text(
        output_paths["evidence_fusion_live_holdout"],
        _render_evidence_fusion_markdown(
            report["gates"]["evidence_fusion_live_holdout"]
        ),
    )
    _write_text(
        output_paths["rollback_validation"],
        _render_rollback_markdown(report["gates"]["rollback_validation"]),
    )
    _write_text(output_paths["stage8_gate_closure"], _serialize_json(report))
    return report
