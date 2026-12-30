"""Stage 20 WP2 release-candidate asset binding.

The candidate inventory binds source, models, data, runtime dependencies,
services, verification evidence and rollback expectations without creating a
formal Release Manifest or changing production assets.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
from typing import Any

from matcurvs_patch.runtime.release_manifest import RELEASE_SCHEMA


INVENTORY_SCHEMA = "mat-ai/stage20-release-candidate-inventory/v1"
CHECK_SCHEMA = "mat-ai/stage20-release-candidate-check/v1"
ASSET_SCHEMA_VERSION = "mat-ai/stage20-release-candidate-asset-schema/v1"
CANDIDATE_KIND = "release_candidate"
DEFAULT_OUTPUT_DIR_REL = Path("docs/release/stage20")
DESIGN_NAME = "RELEASE_CANDIDATE_DESIGN.md"
ASSET_SCHEMA_NAME = "RELEASE_CANDIDATE_ASSET_SCHEMA.json"
INVENTORY_NAME = "release_candidate_inventory.json"
FORMAL_RELEASE_MANIFEST_REL = Path("data/release_manifest.json")
DEFAULT_MAX_AUTO_HASH_BYTES = 512 * 1024 * 1024
FILE_CHUNK_BYTES = 1024 * 1024

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
GIT_COMMIT_RE = re.compile(r"^[0-9a-f]{7,64}$")

REQUIRED_ASSET_FIELDS = (
    "asset_id",
    "asset_type",
    "version",
    "source",
    "path",
    "external_reference",
    "sha256",
    "size",
    "verification_status",
    "authorization_status",
    "evidence_reference",
    "release_eligible",
)

ASSET_TYPES = (
    "source_snapshot",
    "model",
    "data",
    "data_manifest",
    "governance_manifest",
    "dataset_control",
    "dependency_manifest",
    "runtime",
    "runtime_configuration",
    "service",
    "verification_evidence",
    "rollback_reference",
)

VERIFICATION_STATUSES = (
    "verified",
    "verified_file_digest",
    "verified_commit",
    "verified_worktree_manifest",
    "present_directory_metadata_only",
    "declared_digest_unverified",
    "present_unhashed",
    "checksum_mismatch",
    "size_mismatch",
    "invalid_metadata",
    "missing",
    "runtime_observed",
    "runtime_unavailable",
    "configuration_bound_runtime_not_probed",
    "evidence_unbound",
    "directory_present_unhashed",
    "manifest_verified_content_digest_unverified",
)

AUTHORIZATION_STATUSES = (
    "approved_for_release",
    "repository_license",
    "local_audit_only",
    "pending_review",
    "not_assessed",
    "not_applicable",
)

SOURCE_ROOTS = (
    "agent",
    "mcp_servers",
    "matcurvs_patch",
    "materials_data_service",
    "model_services",
    "scripts",
    "configs",
    "deploy",
    ".github",
    "web",
    "cloud",
)

SOURCE_TOP_LEVEL_FILES = (
    "LICENSE",
    "README.md",
    "SKILLS.md",
    "AGENTS.md",
    "CHANGELOG.md",
    "CONTRIBUTING.md",
    "config.example.json",
    "pyproject.toml",
    "setup.cfg",
)

EXTERNAL_SOURCE_REVIEW_REL = Path(
    "configs/data_governance/external_source_reviews.v1.json"
)
EXTERNAL_SOURCE_REGISTRY_REL = Path(
    "configs/data_governance/external_sources.v1.json"
)
STAGE14_ADAPTER_INVENTORY_REL = Path(
    "data/reports/stage14/stage14_adapter_inventory.json"
)
MODEL_MANIFEST_REL = Path("deploy/model_assets.manifest.json")
MCP_REGISTRY_REL = Path("deploy/mcp_registry.json")
MATCURVS_DATASET_MANIFEST_REL = Path(
    "data/governance/matcurvs_l1_stage4_v1/dataset_manifest.json"
)
MATCURVS_HOLDOUT_LOCK_REL = Path(
    "data/governance/matcurvs_l1_stage4_v1/holdout_lock.json"
)

VERIFICATION_REPORT_PATHS = (
    "data/reports/stage8/stage8_acceptance.json",
    "data/reports/stage8/current_release_audit.json",
    "data/reports/stage8/evidence_fusion_live_holdout.json",
    "data/reports/stage8/rollback_validation.json",
    "data/reports/stage14/stage14_acceptance.json",
    "data/reports/stage15/stage15_acceptance.json",
    "data/reports/stage16/stage16_acceptance.json",
    "data/reports/stage17/stage17_acceptance.json",
    "data/reports/stage18/stage18_acceptance.json",
    "data/reports/stage19/stage19_acceptance.json",
    "data/reports/stage19/stage19_release_gate_audit.json",
    "data/reports/stage19/stage19_rollback_readiness.json",
    "docs/release/stage20/stage20_baseline_audit.json",
    "docs/release/stage20/stage20_git_change_inventory.json",
)

GATE_DEFINITIONS: tuple[tuple[str, str, tuple[str, ...], str], ...] = (
    (
        "code_checks",
        "代码检查",
        (
            "docs/release/stage20/stage20_git_change_inventory.json",
            "data/reports/stage19/stage19_release_gate_audit.json",
        ),
        "在已提交且干净的候选版本上生成代码检查结果",
    ),
    (
        "unit_tests",
        "单元测试",
        ("agent/tests",),
        "在候选代码摘要上执行聚合并保存测试结果",
    ),
    (
        "mcp_contract_tests",
        "MCP 契约测试",
        (
            "deploy/mcp_registry.json",
            "data/reports/stage7/stage7_acceptance.json",
        ),
        "重新验证 7 个 MCP Server 和 41 个工具契约",
    ),
    (
        "agent_e2e_tests",
        "Agent E2E 测试",
        ("data/reports/stage18/stage18_acceptance.json",),
        "将端到端行为结果绑定到当前候选版本",
    ),
    (
        "model_loading",
        "模型加载测试",
        (
            "deploy/model_assets.manifest.json",
            "data/reports/stage8/live_model_acceptance.json",
        ),
        "补齐模型摘要、授权和生产配置后执行候选加载检查",
    ),
    (
        "real_model_inference",
        "模型真实推理测试",
        ("data/reports/stage8/live_model_acceptance.json",),
        "把真实模型推理记录绑定到候选模型 SHA-256",
    ),
    (
        "data_source_and_permissions",
        "数据来源与权限检查",
        (
            "configs/data_governance/external_sources.v1.json",
            "configs/data_governance/external_source_reviews.v1.json",
            "data/reports/stage14/stage14_acceptance.json",
        ),
        "取得材料数据生产访问和再分发授权",
    ),
    (
        "trace",
        "Trace 检查",
        (
            "data/reports/stage18/stage18_trace_audit.json",
            "data/reports/stage8/trace_and_fault_injection.json",
        ),
        "提供绑定候选版本的 Trace 持久化与回放结果",
    ),
    (
        "fault_injection",
        "故障注入测试",
        ("data/reports/stage8/trace_and_fault_injection.json",),
        "在候选版本上重跑故障注入并保存结果",
    ),
    (
        "security_scan",
        "安全扫描",
        (
            "scripts/release_security_check.py",
            "data/reports/stage19/stage19_acceptance.json",
        ),
        "在最终候选快照上重新扫描凭据、路径和发布风险",
    ),
    (
        "release_manifest",
        "Release Manifest 检查",
        ("data/release_manifest.json",),
        "只有门禁通过并获得人工批准后才创建正式 Release Manifest",
    ),
    (
        "rollback_verification",
        "回滚验证",
        (
            "data/reports/stage8/rollback_validation.json",
            "data/reports/stage19/stage19_rollback_readiness.json",
        ),
        "在目标环境完成真实版本切换、恢复和健康检查",
    ),
)

RECOVERY_STEPS = (
    "暂停新任务接收并等待运行中任务退出",
    "确认上一稳定版本的 Git Commit、配置摘要和模型 SHA-256",
    "切回上一版本代码、配置和模型权重",
    "启动服务并检查 ready、核心工具、Trace 与数据访问边界",
)


class Stage20ReleaseCandidateError(RuntimeError):
    """Raised when WP2 cannot safely create or validate its outputs."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(FILE_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_digest(value: Any) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _safe_relative(value: str | Path | None) -> str | None:
    if value is None:
        return None
    raw = str(value).strip()
    if not raw:
        return None
    path = Path(raw)
    if path.is_absolute() or ".." in path.parts:
        return None
    normalized = path.as_posix()
    if normalized == ".":
        return "."
    if normalized.startswith("./"):
        return normalized[2:]
    return normalized


def _read_json(path: Path) -> Any:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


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


def _parse_porcelain_z(payload: bytes) -> list[dict[str, str]]:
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
        entry = {
            "index_status": text[0],
            "worktree_status": text[1],
            "path": text[3:],
        }
        if text[0] in {"R", "C"} and index < len(tokens):
            entry["original_path"] = tokens[index].decode("utf-8", errors="replace")
            index += 1
        entries.append(entry)
    return entries


def _git_snapshot(root: Path) -> dict[str, Any]:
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
    diff_code, _, _ = _run_git(root, "diff", "--check", "--")
    cached_code, _, _ = _run_git(root, "diff", "--cached", "--check", "--")
    entries = _parse_porcelain_z(status_raw) if status_code == 0 else []
    conflicted = {
        "DD", "AU", "UD", "UA", "DU", "AA", "UU",
    }
    counts = {
        "status_entry_count": len(entries),
        "staged_count": sum(
            bool(item["index_status"] not in {" ", "?"}) for item in entries
        ),
        "unstaged_count": sum(
            bool(item["worktree_status"] not in {" ", "?"}) for item in entries
        ),
        "untracked_count": sum(
            item["index_status"] == "?" and item["worktree_status"] == "?"
            for item in entries
        ),
        "conflict_count": sum(
            item["index_status"] + item["worktree_status"] in conflicted
            for item in entries
        ),
    }
    head = head_raw.decode("utf-8", errors="replace").strip() if head_code == 0 else ""
    branch = (
        branch_raw.decode("utf-8", errors="replace").strip()
        if branch_code == 0
        else ""
    )
    return {
        "available": head_code == 0 and status_code == 0,
        "head": head if GIT_COMMIT_RE.fullmatch(head) else None,
        "branch": branch or None,
        "working_tree_clean": status_code == 0 and not entries,
        **counts,
        "diff_check_clean": diff_code == 0 and cached_code == 0,
        "entries": entries,
    }


def _git_visible_files(root: Path) -> tuple[list[str], set[str], bool]:
    tracked_code, tracked_raw, _ = _run_git(root, "ls-files", "-z", "--cached")
    visible_code, visible_raw, _ = _run_git(
        root,
        "ls-files",
        "-z",
        "--cached",
        "--others",
        "--exclude-standard",
    )
    tracked = {
        token.decode("utf-8", errors="replace")
        for token in tracked_raw.split(b"\0")
        if token
    } if tracked_code == 0 else set()
    visible = {
        token.decode("utf-8", errors="replace")
        for token in visible_raw.split(b"\0")
        if token
    } if visible_code == 0 else set()
    available = tracked_code == 0 and visible_code == 0
    if not available:
        for name in SOURCE_ROOTS:
            base = root / name
            if base.is_dir():
                for path in base.rglob("*"):
                    if path.is_file():
                        visible.add(path.relative_to(root).as_posix())
        for name in SOURCE_TOP_LEVEL_FILES:
            if (root / name).is_file():
                visible.add(name)
    return sorted(visible), tracked, available


def _is_source_path(relative: str) -> bool:
    if relative == "config.json":
        return False
    if relative in SOURCE_TOP_LEVEL_FILES:
        return True
    first = Path(relative).parts[0] if Path(relative).parts else ""
    return first in SOURCE_ROOTS


def _repository_license(root: Path) -> str:
    license_path = root / "LICENSE"
    if not license_path.is_file():
        return "unknown"
    try:
        text = license_path.read_text(encoding="utf-8", errors="replace")[:4096]
    except OSError:
        return "unknown"
    if "Apache License" in text and "Version 2.0" in text:
        return "Apache-2.0"
    return "unreviewed"


def _asset(
    *,
    asset_id: str,
    asset_type: str,
    version: str | None,
    source: str | None,
    path: str | None,
    external_reference: str | None,
    sha256: str | None,
    size: int | None,
    verification_status: str,
    authorization_status: str,
    evidence_reference: str | None,
    digest_scope: str = "file",
    declared_sha256: str | None = None,
    required_for_release: bool = True,
    details: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "asset_id": asset_id,
        "asset_type": asset_type,
        "version": version or "unknown",
        "source": source or "unknown",
        "path": path,
        "external_reference": external_reference,
        "sha256": sha256,
        "declared_sha256": declared_sha256,
        "digest_scope": digest_scope,
        "size": size,
        "verification_status": verification_status,
        "authorization_status": authorization_status,
        "evidence_reference": evidence_reference,
        "release_eligible": _release_eligible(
            verification_status=verification_status,
            authorization_status=authorization_status,
        ),
        "required_for_release": required_for_release,
        "details": dict(details or {}),
    }


def _release_eligible(*, verification_status: str, authorization_status: str) -> bool:
    return verification_status in {
        "verified",
        "verified_file_digest",
        "verified_commit",
    } and authorization_status in {
        "approved_for_release",
        "repository_license",
    }


def _source_component(
    root: Path,
    git_snapshot: Mapping[str, Any],
    *,
    max_auto_hash_bytes: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    visible, tracked, git_lists_available = _git_visible_files(root)
    status_by_path = {
        str(item["path"]): item for item in git_snapshot.get("entries", [])
    }
    selected = sorted(path for path in visible if _is_source_path(path))
    files: list[dict[str, Any]] = []
    total_bytes = 0
    complete = True
    status_counts: Counter[str] = Counter()
    for relative in selected:
        path = root / relative
        entry = status_by_path.get(relative)
        if entry is None:
            git_state = "tracked_clean" if relative in tracked else "untracked"
        elif entry["index_status"] == "?" and entry["worktree_status"] == "?":
            git_state = "untracked"
        else:
            git_state = "modified"
        digest: str | None = None
        size: int | None = None
        file_status = "verified_file_digest"
        if path.is_symlink():
            file_status = "present_unhashed"
            complete = False
        elif path.is_file():
            try:
                size = int(path.stat().st_size)
                if size <= max_auto_hash_bytes:
                    digest = _sha256_file(path)
                else:
                    file_status = "present_unhashed"
                    complete = False
            except OSError:
                file_status = "missing"
                complete = False
        else:
            file_status = "missing"
            complete = False
        if size is not None:
            total_bytes += size
        status_counts[git_state] += 1
        files.append({
            "path": relative,
            "sha256": digest,
            "size": size,
            "git_state": git_state,
            "verification_status": file_status,
        })
    manifest_digest = _canonical_digest([
        {
            "path": item["path"],
            "sha256": item["sha256"],
            "size": item["size"],
            "git_state": item["git_state"],
        }
        for item in files
    ])
    license_spdx = _repository_license(root)
    head = git_snapshot.get("head")
    clean = bool(git_snapshot.get("working_tree_clean")) and complete
    if complete and clean and head:
        verify_status = "verified_commit"
    elif complete:
        verify_status = "verified_worktree_manifest"
    else:
        verify_status = "present_unhashed"
    version = f"git:{head}" if head else "git:unavailable"
    if not clean:
        version += "+dirty-or-unhashed"
    asset = _asset(
        asset_id="source:workspace",
        asset_type="source_snapshot",
        version=version,
        source=f"git:{git_snapshot.get('branch') or 'unknown'}",
        path=".",
        external_reference=f"git-commit:{head}" if head else None,
        sha256=manifest_digest,
        size=total_bytes,
        verification_status=verify_status,
        authorization_status=(
            "repository_license" if license_spdx == "Apache-2.0" else "pending_review"
        ),
        evidence_reference="docs/release/stage20/stage20_git_change_inventory.json",
        digest_scope="manifest",
        required_for_release=True,
        details={
            "git_commit": head,
            "branch": git_snapshot.get("branch"),
            "working_tree_clean": bool(git_snapshot.get("working_tree_clean")),
            "diff_check_clean": bool(git_snapshot.get("diff_check_clean")),
            "source_file_count": len(files),
            "git_lists_available": git_lists_available,
            "file_git_state_counts": dict(sorted(status_counts.items())),
            "repository_license": license_spdx,
        },
    )
    component = {
        "asset_ids": [asset["asset_id"]],
        "git_commit": head,
        "branch": git_snapshot.get("branch"),
        "working_tree_clean": bool(git_snapshot.get("working_tree_clean")),
        "source_manifest_digest": manifest_digest,
        "source_file_count": len(files),
        "source_bytes": total_bytes,
        "files": files,
    }
    return component, [asset]


def _declared_digests(root: Path) -> dict[str, str]:
    digests: dict[str, str] = {}

    def visit(value: Any) -> None:
        if isinstance(value, Mapping):
            path_value = value.get("file") or value.get("path")
            digest = value.get("sha256")
            if isinstance(path_value, str) and isinstance(digest, str):
                if SHA256_RE.fullmatch(digest.lower()):
                    digests[path_value.replace("\\", "/")] = digest.lower()
            for nested in value.values():
                visit(nested)
        elif isinstance(value, list):
            for nested in value:
                visit(nested)

    raw_root = root / "data" / "external" / "raw"
    if raw_root.is_dir():
        for manifest in sorted(raw_root.rglob("*manifest*.json")):
            visit(_read_json(manifest))
    return digests


def _matching_declared_digest(
    relative: str, declared: Mapping[str, str]
) -> str | None:
    normalized = relative.replace("\\", "/")
    for source_path, digest in declared.items():
        if source_path.endswith("/" + normalized) or source_path == normalized:
            return digest
    return None


def _directory_metadata(path: Path) -> tuple[int, int]:
    file_count = 0
    total_bytes = 0
    for child in path.rglob("*"):
        if child.is_symlink() or not child.is_file():
            continue
        try:
            total_bytes += int(child.stat().st_size)
            file_count += 1
        except OSError:
            continue
    return file_count, total_bytes


def _model_component(
    root: Path,
    *,
    max_auto_hash_bytes: int,
    hash_large_files: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    manifest = _read_json(root / MODEL_MANIFEST_REL)
    if not isinstance(manifest, Mapping) or not isinstance(
        manifest.get("assets"), list
    ):
        asset = _asset(
            asset_id="model:manifest",
            asset_type="model",
            version="unknown",
            source=str(MODEL_MANIFEST_REL),
            path=MODEL_MANIFEST_REL.as_posix(),
            external_reference=None,
            sha256=None,
            size=None,
            verification_status="missing",
            authorization_status="pending_review",
            evidence_reference=MODEL_MANIFEST_REL.as_posix(),
            required_for_release=True,
            details={"reason": "model_assets_manifest_missing_or_invalid"},
        )
        return {
            "asset_ids": [asset["asset_id"]],
            "manifest_path": MODEL_MANIFEST_REL.as_posix(),
            "manifest_present": False,
            "asset_count": 0,
        }, [asset]

    assets: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    for index, raw_asset in enumerate(manifest["assets"]):
        if not isinstance(raw_asset, Mapping):
            continue
        model_id = str(raw_asset.get("id") or f"model-{index}")
        paths = [str(item) for item in raw_asset.get("paths") or [] if str(item)]
        checked_paths = [_safe_relative(item) for item in paths]
        valid_paths = [item for item in checked_paths if item]
        selected: str | None = None
        selected_path: Path | None = None
        missing_paths: list[str] = []
        for relative in valid_paths:
            candidate = root / relative
            if candidate.exists():
                selected = relative
                selected_path = candidate
                break
            missing_paths.append(relative)

        expected_sha = str(raw_asset.get("sha256") or "").lower() or None
        expected_bytes = raw_asset.get("bytes")
        if not isinstance(expected_bytes, int) or expected_bytes < 0:
            expected_bytes = None
        size: int | None = None
        actual_sha: str | None = None
        verify_status = "missing"
        file_count: int | None = None
        selected_is_symlink = False

        if selected_path is not None and selected is not None:
            selected_is_symlink = selected_path.is_symlink()
            if selected_path.is_dir():
                file_count, size = _directory_metadata(selected_path)
                verify_status = "present_directory_metadata_only"
            elif selected_path.is_file():
                size = int(selected_path.stat().st_size)
                if expected_bytes is not None and size != expected_bytes:
                    verify_status = "size_mismatch"
                elif (
                    expected_sha
                    and (size <= max_auto_hash_bytes or hash_large_files)
                ) or size <= max_auto_hash_bytes:
                    actual_sha = _sha256_file(selected_path)
                    if expected_sha and actual_sha != expected_sha:
                        verify_status = "checksum_mismatch"
                    elif expected_sha:
                        verify_status = "verified"
                    else:
                        verify_status = "verified_file_digest"
                elif expected_sha:
                    verify_status = "declared_digest_unverified"
                else:
                    verify_status = "present_unhashed"
            else:
                verify_status = "invalid_metadata"

        source_meta = raw_asset.get("source") or {}
        download_meta = raw_asset.get("download") or {}
        revision = (
            download_meta.get("revision")
            or source_meta.get("revision")
            or (f"sha256:{expected_sha[:16]}" if expected_sha else None)
        )
        source_repo = (
            download_meta.get("repository")
            or source_meta.get("repository")
            or source_meta.get("kind")
        )
        source_kind = download_meta.get("kind") or source_meta.get("kind") or "manifest"
        source_text = f"{source_kind}:{source_repo}" if source_repo else str(MODEL_MANIFEST_REL)
        if revision:
            source_text += f"@{revision}"
        required = bool(
            set(raw_asset.get("profiles") or []) & {"chat", "full_demo", "project_models"}
        )
        details = {
            "role": raw_asset.get("role"),
            "profiles": list(raw_asset.get("profiles") or []),
            "runtime": raw_asset.get("runtime"),
            "fallback": raw_asset.get("fallback"),
            "license": raw_asset.get("license"),
            "candidate_paths": paths,
            "missing_candidate_paths": missing_paths,
            "path_is_symlink": selected_is_symlink,
            "directory_file_count": file_count,
            "expected_bytes": expected_bytes,
            "source_metadata": source_meta,
            "download_metadata": download_meta,
        }
        asset = _asset(
            asset_id=f"model:{model_id}",
            asset_type="model",
            version=str(revision or "unpinned"),
            source=source_text,
            path=selected,
            external_reference=(
                str(download_meta.get("repository") or source_meta.get("repository"))
                if download_meta.get("repository") or source_meta.get("repository")
                else None
            ),
            sha256=actual_sha,
            size=size,
            verification_status=verify_status,
            authorization_status="pending_review",
            evidence_reference=f"{MODEL_MANIFEST_REL.as_posix()}#{model_id}",
            digest_scope="file" if selected_path and selected_path.is_file() else "none",
            declared_sha256=expected_sha,
            required_for_release=required,
            details=details,
        )
        assets.append(asset)
        summaries.append({
            "asset_id": asset["asset_id"],
            "model_id": model_id,
            "selected_path": selected,
            "verification_status": verify_status,
            "required_for_release": required,
        })

    component = {
        "asset_ids": [item["asset_id"] for item in assets],
        "manifest_path": MODEL_MANIFEST_REL.as_posix(),
        "manifest_version": manifest.get("schema_version"),
        "asset_count": len(assets),
        "models": summaries,
    }
    return component, assets


def _observe_file(
    root: Path,
    relative: str,
    *,
    max_auto_hash_bytes: int,
) -> dict[str, Any]:
    safe = _safe_relative(relative)
    if safe is None:
        return {
            "path": relative,
            "exists": False,
            "sha256": None,
            "size": None,
            "verification_status": "invalid_metadata",
        }
    path = root / safe
    if not path.exists():
        return {
            "path": safe,
            "exists": False,
            "sha256": None,
            "size": None,
            "verification_status": "missing",
        }
    if path.is_dir():
        return {
            "path": safe,
            "exists": True,
            "sha256": None,
            "size": None,
            "verification_status": "directory_present_unhashed",
        }
    if not path.is_file():
        return {
            "path": safe,
            "exists": True,
            "sha256": None,
            "size": None,
            "verification_status": "invalid_metadata",
        }
    size = int(path.stat().st_size)
    digest = _sha256_file(path) if size <= max_auto_hash_bytes else None
    return {
        "path": safe,
        "exists": True,
        "sha256": digest,
        "size": size,
        "verification_status": (
            "verified_file_digest" if digest else "present_unhashed"
        ),
    }


def _data_component(
    root: Path,
    *,
    max_auto_hash_bytes: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    review = _read_json(root / EXTERNAL_SOURCE_REVIEW_REL)
    adapter_inventory = _read_json(root / STAGE14_ADAPTER_INVENTORY_REL)
    adapter_by_id: dict[str, Mapping[str, Any]] = {}
    if isinstance(adapter_inventory, Mapping):
        for record in adapter_inventory.get("records") or []:
            if isinstance(record, Mapping) and record.get("dataset_id"):
                adapter_by_id[str(record["dataset_id"])] = record
    review_sources: list[Mapping[str, Any]] = []
    if isinstance(review, Mapping):
        review_sources = [
            item for item in review.get("sources") or [] if isinstance(item, Mapping)
        ]
    declared = _declared_digests(root)
    assets: list[dict[str, Any]] = []
    source_summaries: list[dict[str, Any]] = []

    for source in review_sources:
        dataset_id = str(source.get("dataset_id") or "unknown")
        adapter = adapter_by_id.get(dataset_id, {})
        candidates = list(adapter.get("raw_assets") or []) + list(
            adapter.get("staging_assets") or []
        )
        existing_candidates: list[tuple[int, str]] = []
        for item in candidates:
            if not isinstance(item, Mapping):
                continue
            relative = _safe_relative(item.get("path"))
            if relative and (root / relative).is_file():
                size = int((root / relative).stat().st_size)
                existing_candidates.append((size, relative))
        primary: str | None = None
        if existing_candidates:
            primary = sorted(existing_candidates, key=lambda pair: (-pair[0], pair[1]))[0][1]
        declared_sha = (
            _matching_declared_digest(primary, declared) if primary else None
        )
        size: int | None = None
        actual_sha: str | None = None
        verify_status = "missing"
        if primary:
            primary_path = root / primary
            size = int(primary_path.stat().st_size)
            if size <= max_auto_hash_bytes:
                actual_sha = _sha256_file(primary_path)
                if declared_sha and actual_sha != declared_sha:
                    verify_status = "checksum_mismatch"
                else:
                    verify_status = "verified_file_digest"
            elif declared_sha:
                verify_status = "declared_digest_unverified"
            else:
                verify_status = "present_unhashed"
        exposure_allowed = adapter.get("service_exposure_allowed") is True
        license_verified = adapter.get("license_verified") is True
        authorization = (
            "approved_for_release"
            if exposure_allowed and license_verified
            else "local_audit_only"
        )
        details = {
            "dataset_name": source.get("dataset_name"),
            "review_status": source.get("review_status"),
            "license": adapter.get("license") or source.get("license"),
            "license_verified": adapter.get("license_verified"),
            "download_allowed": source.get("download_allowed"),
            "training_allowed": source.get("training_allowed"),
            "evaluation_allowed": source.get("evaluation_allowed"),
            "commercial_use": source.get("commercial_use"),
            "redistribution": source.get("redistribution"),
            "adapter_verified": adapter.get("adapter_verified"),
            "science_verified": adapter.get("science_verified"),
            "service_exposure_allowed": adapter.get("service_exposure_allowed"),
            "record_count": adapter.get("record_count"),
            "record_counts": adapter.get("record_counts"),
            "unit_boundaries": adapter.get("unit_boundaries"),
            "files": [
                _safe_relative(item.get("path"))
                for item in candidates
                if isinstance(item, Mapping) and _safe_relative(item.get("path"))
            ],
            "declared_digest_source": (
                STAGE14_ADAPTER_INVENTORY_REL.as_posix()
                if declared_sha
                else None
            ),
        }
        asset = _asset(
            asset_id=f"data:{dataset_id}",
            asset_type="data",
            version=str(source.get("version") or adapter.get("version") or "unknown"),
            source=str(source.get("source_url") or adapter.get("adapter") or dataset_id),
            path=primary,
            external_reference=source.get("source_url"),
            sha256=actual_sha,
            size=size,
            verification_status=verify_status,
            authorization_status=authorization,
            evidence_reference=STAGE14_ADAPTER_INVENTORY_REL.as_posix(),
            digest_scope="file" if primary else "none",
            declared_sha256=declared_sha,
            required_for_release=True,
            details=details,
        )
        assets.append(asset)
        source_summaries.append({
            "asset_id": asset["asset_id"],
            "dataset_id": dataset_id,
            "path": primary,
            "verification_status": verify_status,
            "authorization_status": authorization,
        })

    for relative in (
        EXTERNAL_SOURCE_REGISTRY_REL,
        EXTERNAL_SOURCE_REVIEW_REL,
    ):
        observed = _observe_file(
            root, relative.as_posix(), max_auto_hash_bytes=max_auto_hash_bytes
        )
        assets.append(_asset(
            asset_id=f"governance:{relative.stem}",
            asset_type="governance_manifest",
            version="schema-declared",
            source=relative.as_posix(),
            path=relative.as_posix(),
            external_reference=None,
            sha256=observed["sha256"],
            size=observed["size"],
            verification_status=observed["verification_status"],
            authorization_status="not_applicable",
            evidence_reference=relative.as_posix(),
            required_for_release=True,
        ))

    raw_root = root / "data" / "external" / "raw"
    if raw_root.is_dir():
        for manifest in sorted(raw_root.rglob("*manifest*.json")):
            relative = manifest.relative_to(root).as_posix()
            observed = _observe_file(
                root, relative, max_auto_hash_bytes=max_auto_hash_bytes
            )
            assets.append(_asset(
                asset_id=f"data-manifest:{_canonical_digest(relative)[:12]}",
                asset_type="data_manifest",
                version=f"sha256:{observed['sha256'][:16]}"
                if observed["sha256"]
                else "unhashed",
                source="data/external/raw",
                path=relative,
                external_reference=None,
                sha256=observed["sha256"],
                size=observed["size"],
                verification_status=observed["verification_status"],
                authorization_status="local_audit_only",
                evidence_reference=relative,
                required_for_release=False,
            ))

    dataset_manifest = _read_json(root / MATCURVS_DATASET_MANIFEST_REL)
    if isinstance(dataset_manifest, Mapping):
        observed = _observe_file(
            root,
            MATCURVS_DATASET_MANIFEST_REL.as_posix(),
            max_auto_hash_bytes=max_auto_hash_bytes,
        )
        dataset_asset = _asset(
            asset_id="data:matcurvs-l1-stage4-v1",
            asset_type="data",
            version=str(dataset_manifest.get("dataset_version") or "unknown"),
            source=str(dataset_manifest.get("source") or "matcurvs_l1"),
            path=MATCURVS_DATASET_MANIFEST_REL.as_posix(),
            external_reference=None,
            sha256=observed["sha256"],
            size=observed["size"],
            verification_status=(
                "manifest_verified_content_digest_unverified"
                if observed["verification_status"] == "verified_file_digest"
                else observed["verification_status"]
            ),
            authorization_status="local_audit_only",
            evidence_reference=MATCURVS_DATASET_MANIFEST_REL.as_posix(),
            required_for_release=True,
            details={
                "source_version": dataset_manifest.get("source_version"),
                "dataset_digest": dataset_manifest.get("dataset_digest"),
                "split_counts": dataset_manifest.get("split_counts"),
                "sample_count": dataset_manifest.get("sample_count"),
                "curve_count": dataset_manifest.get("curve_count"),
                "holdout_locked": dataset_manifest.get("holdout_locked"),
                "publication_eligible": dataset_manifest.get("publication_eligible"),
                "manifest_sha256": dataset_manifest.get("manifest_sha256"),
            },
        )
        assets.append(dataset_asset)
        source_summaries.append({
            "asset_id": dataset_asset["asset_id"],
            "dataset_id": "matcurvs_l1",
            "path": MATCURVS_DATASET_MANIFEST_REL.as_posix(),
            "verification_status": dataset_asset["verification_status"],
            "authorization_status": dataset_asset["authorization_status"],
        })
    if (root / MATCURVS_HOLDOUT_LOCK_REL).is_file():
        observed = _observe_file(
            root,
            MATCURVS_HOLDOUT_LOCK_REL.as_posix(),
            max_auto_hash_bytes=max_auto_hash_bytes,
        )
        assets.append(_asset(
            asset_id="data:matcurvs-holdout-lock",
            asset_type="dataset_control",
            version="stage4-v1",
            source="matcurvs_l1",
            path=MATCURVS_HOLDOUT_LOCK_REL.as_posix(),
            external_reference=None,
            sha256=observed["sha256"],
            size=observed["size"],
            verification_status=observed["verification_status"],
            authorization_status="local_audit_only",
            evidence_reference=MATCURVS_HOLDOUT_LOCK_REL.as_posix(),
            required_for_release=False,
            details={"holdout_must_remain_locked": True},
        ))

    component = {
        "asset_ids": [item["asset_id"] for item in assets],
        "external_sources": source_summaries,
        "governance_manifest_paths": [
            EXTERNAL_SOURCE_REGISTRY_REL.as_posix(),
            EXTERNAL_SOURCE_REVIEW_REL.as_posix(),
        ],
        "matcurvs_dataset_manifest": MATCURVS_DATASET_MANIFEST_REL.as_posix(),
        "production_access_authorized": False,
    }
    return component, assets


def _gpu_observation() -> dict[str, Any]:
    executable = shutil.which("nvidia-smi")
    if not executable:
        return {
            "available": False,
            "verification_status": "runtime_unavailable",
            "reason": "nvidia-smi_not_found",
        }
    try:
        completed = subprocess.run(
            [
                executable,
                "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=8,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return {
            "available": False,
            "verification_status": "runtime_unavailable",
            "reason": "nvidia_smi_probe_failed",
        }
    if completed.returncode != 0:
        return {
            "available": False,
            "verification_status": "runtime_unavailable",
            "reason": f"nvidia_smi_exit_{completed.returncode}",
        }
    devices: list[dict[str, Any]] = []
    for line in completed.stdout.splitlines():
        parts = [item.strip() for item in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            memory_mib = int(float(parts[2]))
        except ValueError:
            memory_mib = None
        devices.append({
            "name": parts[0],
            "driver_version": parts[1],
            "memory_mib": memory_mib,
        })
    return {
        "available": bool(devices),
        "verification_status": "runtime_observed" if devices else "runtime_unavailable",
        "devices": devices,
    }


def _runtime_and_dependencies(
    root: Path,
    *,
    max_auto_hash_bytes: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    assets: list[dict[str, Any]] = []
    python_asset = _asset(
        asset_id="runtime:python",
        asset_type="runtime",
        version=platform.python_version(),
        source=f"python:{platform.python_implementation()}",
        path=None,
        external_reference="runtime://python",
        sha256=None,
        size=None,
        verification_status="runtime_observed",
        authorization_status="not_applicable",
        evidence_reference="runtime://current-process",
        digest_scope="none",
        required_for_release=True,
        details={
            "implementation": platform.python_implementation(),
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
        },
    )
    assets.append(python_asset)
    gpu = _gpu_observation()
    gpu_asset = _asset(
        asset_id="runtime:gpu",
        asset_type="runtime",
        version=(
            ",".join(sorted({item.get("driver_version") or "unknown" for item in gpu.get("devices", [])}))
            if gpu.get("devices")
            else "unavailable"
        ),
        source="nvidia-smi" if gpu.get("available") else "runtime-probe",
        path=None,
        external_reference="runtime://gpu",
        sha256=None,
        size=None,
        verification_status=str(gpu["verification_status"]),
        authorization_status="not_applicable",
        evidence_reference="runtime://nvidia-smi-read-only",
        digest_scope="none",
        required_for_release=False,
        details=gpu,
    )
    assets.append(gpu_asset)

    dependency_assets: list[dict[str, Any]] = []
    deploy_dir = root / "deploy"
    for requirement in sorted(deploy_dir.glob("requirements*.txt")):
        relative = requirement.relative_to(root).as_posix()
        observed = _observe_file(
            root, relative, max_auto_hash_bytes=max_auto_hash_bytes
        )
        asset = _asset(
            asset_id=f"dependency:{requirement.name}",
            asset_type="dependency_manifest",
            version=(
                f"sha256:{observed['sha256'][:16]}"
                if observed["sha256"]
                else "unhashed"
            ),
            source="deploy",
            path=relative,
            external_reference=None,
            sha256=observed["sha256"],
            size=observed["size"],
            verification_status=observed["verification_status"],
            authorization_status="not_assessed",
            evidence_reference=relative,
            required_for_release=True,
        )
        dependency_assets.append(asset)
        assets.append(asset)

    config_example = root / "config.example.json"
    if config_example.is_file():
        observed = _observe_file(
            root,
            "config.example.json",
            max_auto_hash_bytes=max_auto_hash_bytes,
        )
        config_payload = _read_json(config_example)
        assets.append(_asset(
            asset_id="runtime:config-example",
            asset_type="runtime_configuration",
            version=(
                f"sha256:{observed['sha256'][:16]}"
                if observed["sha256"]
                else "unhashed"
            ),
            source="repository",
            path="config.example.json",
            external_reference=None,
            sha256=observed["sha256"],
            size=observed["size"],
            verification_status=observed["verification_status"],
            authorization_status="not_applicable",
            evidence_reference="config.example.json",
            required_for_release=True,
            details={
                "max_tries": (
                    ((config_payload or {}).get("agent") or {}).get("max_tries")
                    if isinstance(config_payload, Mapping)
                    else None
                ),
                "local_config_excluded": True,
            },
        ))

    component = {
        "asset_ids": [item["asset_id"] for item in assets],
        "python": python_asset["details"],
        "gpu": gpu,
        "dependency_manifest_count": len(dependency_assets),
        "local_runtime_config_excluded": True,
    }
    return component, assets


def _service_component(
    root: Path,
    git_snapshot: Mapping[str, Any],
    *,
    max_auto_hash_bytes: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    assets: list[dict[str, Any]] = []
    registry = _read_json(root / MCP_REGISTRY_REL)
    servers: list[Mapping[str, Any]] = []
    registry_version = "unknown"
    if isinstance(registry, Mapping):
        registry_version = str(registry.get("version") or "unknown")
        servers = [
            item for item in registry.get("servers") or [] if isinstance(item, Mapping)
        ]
    for server in servers:
        name = str(server.get("name") or "unnamed")
        module = str(server.get("module") or "")
        module_path = module.replace(".", "/") + ".py" if module else None
        if module_path and not (root / module_path).is_file():
            module_path = MCP_REGISTRY_REL.as_posix()
        path = module_path or MCP_REGISTRY_REL.as_posix()
        observed = _observe_file(
            root, path, max_auto_hash_bytes=max_auto_hash_bytes
        )
        tools = server.get("tools") or []
        assets.append(_asset(
            asset_id=f"service:mcp-{name}",
            asset_type="service",
            version=f"registry-v{registry_version}",
            source=str(MCP_REGISTRY_REL),
            path=observed["path"],
            external_reference=(
                f"mcp:{name}:{server.get('port')}{server.get('http_path') or '/mcp'}"
            ),
            sha256=observed["sha256"],
            size=observed["size"],
            verification_status="configuration_bound_runtime_not_probed",
            authorization_status="not_applicable",
            evidence_reference=MCP_REGISTRY_REL.as_posix(),
            required_for_release=True,
            details={
                "module": module,
                "port": server.get("port"),
                "http_path": server.get("http_path"),
                "tool_count": len(tools),
                "tool_names": [
                    str(tool.get("name"))
                    for tool in tools
                    if isinstance(tool, Mapping)
                ],
                "runtime_probe_performed": False,
            },
        ))

    head = git_snapshot.get("head")
    for asset_id, path, source, details in (
        (
            "service:agent-api",
            "agent/api.py",
            "repository",
            {"runtime_probe_performed": False},
        ),
        (
            "service:model-serving",
            MODEL_MANIFEST_REL.as_posix(),
            "deploy",
            {
                "runtime_probe_performed": False,
                "runtime": "llama-server or approved OpenAI-compatible backend",
            },
        ),
    ):
        observed = _observe_file(
            root, path, max_auto_hash_bytes=max_auto_hash_bytes
        )
        assets.append(_asset(
            asset_id=asset_id,
            asset_type="service",
            version=f"git:{head}" if head else "git:unavailable",
            source=source,
            path=observed["path"],
            external_reference=f"service:{asset_id.split(':', 1)[1]}",
            sha256=observed["sha256"],
            size=observed["size"],
            verification_status="configuration_bound_runtime_not_probed",
            authorization_status="not_applicable",
            evidence_reference=path,
            required_for_release=True,
            details=details,
        ))

    component = {
        "asset_ids": [item["asset_id"] for item in assets],
        "mcp_registry_path": MCP_REGISTRY_REL.as_posix(),
        "mcp_server_count": len(servers),
        "mcp_tool_count": sum(
            len(server.get("tools") or []) for server in servers
        ),
        "runtime_probe_performed": False,
    }
    return component, assets


def _verification_component(
    root: Path,
    *,
    max_auto_hash_bytes: int,
    extra_report_paths: Sequence[str | Path] = (),
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    assets: list[dict[str, Any]] = []
    report_summaries: list[dict[str, Any]] = []
    report_paths: list[str] = []
    seen_report_paths: set[str] = set()
    for value in (*VERIFICATION_REPORT_PATHS, *extra_report_paths):
        normalized = Path(value).as_posix()
        if normalized in seen_report_paths:
            continue
        seen_report_paths.add(normalized)
        report_paths.append(normalized)
    for relative in report_paths:
        observed = _observe_file(
            root, relative, max_auto_hash_bytes=max_auto_hash_bytes
        )
        payload = _read_json(root / relative) if observed["exists"] else None
        status = payload.get("status") if isinstance(payload, Mapping) else None
        ok = payload.get("ok") if isinstance(payload, Mapping) else None
        release_ready = (
            payload.get("release_ready") if isinstance(payload, Mapping) else None
        )
        schema_version = (
            payload.get("schema_version") if isinstance(payload, Mapping) else None
        )
        verification_status = (
            "evidence_unbound" if observed["exists"] else "missing"
        )
        asset = _asset(
            asset_id=f"verification:{_canonical_digest(relative)[:12]}",
            asset_type="verification_evidence",
            version=str(schema_version or "unknown"),
            source="repository-evidence",
            path=relative,
            external_reference=None,
            sha256=observed["sha256"],
            size=observed["size"],
            verification_status=verification_status,
            authorization_status="not_applicable",
            evidence_reference=relative,
            required_for_release=True,
            details={
                "report_status": status,
                "report_ok": ok,
                "report_release_ready": release_ready,
                "bound_to_clean_candidate_commit": False,
            },
        )
        assets.append(asset)
        report_summaries.append({
            "asset_id": asset["asset_id"],
            "path": relative,
            "exists": observed["exists"],
            "report_status": status,
            "report_ok": ok,
            "report_release_ready": release_ready,
            "bound_to_clean_candidate_commit": False,
        })

    component = {
        "asset_ids": [item["asset_id"] for item in assets],
        "reports": report_summaries,
        "candidate_bound_unit_test_aggregate_present": False,
        "candidate_bound_security_scan_present": False,
        "candidate_bound_e2e_present": False,
        "historical_evidence_promoted_to_release": False,
    }
    return component, assets


def _gate_bindings(
    root: Path,
    git_snapshot: Mapping[str, Any],
    *,
    max_auto_hash_bytes: int,
) -> list[dict[str, Any]]:
    stage19 = _read_json(
        root / "data/reports/stage19/stage19_release_gate_audit.json"
    )
    audit_gates: dict[str, Mapping[str, Any]] = {}
    if isinstance(stage19, Mapping):
        for gate in stage19.get("gates") or []:
            if isinstance(gate, Mapping) and gate.get("id"):
                audit_gates[str(gate["id"])] = gate
    bindings: list[dict[str, Any]] = []
    for gate_id, title, evidence_paths, closure_requirement in GATE_DEFINITIONS:
        source_gate = audit_gates.get(gate_id, {})
        evidence: list[dict[str, Any]] = []
        for relative in evidence_paths:
            observed = _observe_file(
                root, relative, max_auto_hash_bytes=max_auto_hash_bytes
            )
            evidence.append({
                "reference": relative,
                "exists": observed["exists"],
                "sha256": observed["sha256"],
                "size": observed["size"],
                "verification_status": observed["verification_status"],
            })
        source_status = source_gate.get("status") or "not_audited"
        source_release_bound = bool(source_gate.get("release_bound"))
        all_present = all(item["exists"] for item in evidence)
        candidate_eligible = bool(
            source_release_bound
            and all_present
            and git_snapshot.get("working_tree_clean")
        )
        bindings.append({
            "gate_id": gate_id,
            "title": title,
            "source_status": source_status,
            "source_release_bound": source_release_bound,
            "evidence": evidence,
            "all_linked_evidence_present": all_present,
            "candidate_verification_status": (
                "verified_candidate_bound"
                if candidate_eligible
                else "needs_candidate_rebind"
            ),
            "candidate_release_eligible": candidate_eligible,
            "closure_requirement": closure_requirement,
            "blocking": not candidate_eligible,
        })
    return bindings


def _rollback_component(root: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    formal_manifest = root / FORMAL_RELEASE_MANIFEST_REL
    rollback_report = root / "data/reports/stage8/rollback_validation.json"
    rollback_payload = _read_json(rollback_report)
    actual_verified = bool(
        isinstance(rollback_payload, Mapping)
        and rollback_payload.get("actual_rollback_verified") is True
    )
    asset = _asset(
        asset_id="rollback:previous-release",
        asset_type="rollback_reference",
        version="missing",
        source="release-history",
        path=None,
        external_reference="release-history://previous-release",
        sha256=None,
        size=None,
        verification_status="missing",
        authorization_status="not_applicable",
        evidence_reference="data/reports/stage8/rollback_validation.json",
        required_for_release=True,
        details={
            "formal_release_manifest_present": formal_manifest.is_file(),
            "formal_manifest_path": FORMAL_RELEASE_MANIFEST_REL.as_posix(),
            "actual_rollback_verified": actual_verified,
            "isolated_fixture_does_not_count_as_real_rollback": True,
        },
    )
    component = {
        "asset_ids": [asset["asset_id"]],
        "previous_release_candidate": None,
        "formal_release_manifest_present": formal_manifest.is_file(),
        "actual_rollback_verified": actual_verified,
        "real_rollback_performed": False,
        "recovery_steps": list(RECOVERY_STEPS),
    }
    return component, [asset]


def _asset_schema_document() -> dict[str, Any]:
    return {
        "schema_version": ASSET_SCHEMA_VERSION,
        "schema_kind": "release_candidate_asset_schema",
        "description": (
            "非正式发布候选资产清单约束。候选状态可以包含 missing、"
            "pending_review 和未绑定证据，不得伪装为正式发布通过。"
        ),
        "release_candidate_schema": INVENTORY_SCHEMA,
        "compatible_release_manifest_schema": RELEASE_SCHEMA,
        "candidate_only": True,
        "formal_release_manifest_allowed": False,
        "required_asset_fields": list(REQUIRED_ASSET_FIELDS),
        "required_top_level_fields": [
            "schema_version",
            "candidate_kind",
            "candidate_id",
            "generated_at",
            "official",
            "release_manifest",
            "release_ready",
            "git",
            "summary",
            "assets",
            "components",
            "gates",
            "blockers",
            "boundaries",
            "candidate_digest",
        ],
        "asset_types": list(ASSET_TYPES),
        "verification_status_enum": list(VERIFICATION_STATUSES),
        "authorization_status_enum": list(AUTHORIZATION_STATUSES),
        "missing_asset_contract": {
            "verification_status": "missing",
            "release_eligible": False,
        },
        "component_names": [
            "source_code",
            "model_assets",
            "data_assets",
            "runtime",
            "services",
            "verification",
            "rollback",
        ],
        "json_schema": {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "$id": INVENTORY_SCHEMA,
            "type": "object",
            "additionalProperties": True,
            "required": [
                "schema_version",
                "candidate_kind",
                "candidate_id",
                "generated_at",
                "official",
                "release_manifest",
                "release_ready",
                "git",
                "summary",
                "assets",
                "components",
                "gates",
                "blockers",
                "boundaries",
                "candidate_digest",
            ],
            "properties": {
                "schema_version": {"const": INVENTORY_SCHEMA},
                "candidate_kind": {"const": CANDIDATE_KIND},
                "candidate_id": {"type": "string", "minLength": 1},
                "generated_at": {"type": "string", "format": "date-time"},
                "official": {"const": False},
                "release_manifest": {"const": False},
                "release_ready": {"type": "boolean"},
                "git": {"type": "object"},
                "summary": {"type": "object"},
                "assets": {
                    "type": "array",
                    "items": {"$ref": "#/$defs/asset"},
                },
                "components": {
                    "type": "object",
                    "required": [
                        "source_code",
                        "model_assets",
                        "data_assets",
                        "runtime",
                        "services",
                        "verification",
                        "rollback",
                    ],
                },
                "gates": {
                    "type": "array",
                    "items": {"$ref": "#/$defs/gate"},
                },
                "blockers": {"type": "array", "items": {"type": "string"}},
                "boundaries": {"type": "object"},
                "candidate_digest": {
                    "type": "string",
                    "pattern": "^[0-9a-f]{64}$",
                },
            },
            "$defs": {
                "asset": {
                    "type": "object",
                    "required": list(REQUIRED_ASSET_FIELDS),
                    "properties": {
                        "asset_id": {"type": "string", "minLength": 1},
                        "asset_type": {"enum": list(ASSET_TYPES)},
                        "version": {"type": "string", "minLength": 1},
                        "source": {"type": "string", "minLength": 1},
                        "path": {"type": ["string", "null"]},
                        "external_reference": {"type": ["string", "null"]},
                        "sha256": {
                            "type": ["string", "null"],
                            "pattern": "^[0-9a-f]{64}$",
                        },
                        "size": {"type": ["integer", "null"], "minimum": 0},
                        "verification_status": {
                            "enum": list(VERIFICATION_STATUSES)
                        },
                        "authorization_status": {
                            "enum": list(AUTHORIZATION_STATUSES)
                        },
                        "evidence_reference": {"type": ["string", "null"]},
                        "release_eligible": {"type": "boolean"},
                    },
                },
                "gate": {
                    "type": "object",
                    "required": [
                        "gate_id",
                        "title",
                        "source_status",
                        "source_release_bound",
                        "evidence",
                        "candidate_verification_status",
                        "candidate_release_eligible",
                        "blocking",
                    ],
                    "properties": {
                        "gate_id": {"type": "string", "minLength": 1},
                        "title": {"type": "string", "minLength": 1},
                        "source_status": {"type": "string"},
                        "source_release_bound": {"type": "boolean"},
                        "evidence": {"type": "array", "items": {"type": "object"}},
                        "candidate_verification_status": {"type": "string"},
                        "candidate_release_eligible": {"type": "boolean"},
                        "blocking": {"type": "boolean"},
                    },
                },
            },
        },
    }


def _candidate_digest(payload: Mapping[str, Any]) -> str:
    core = dict(payload)
    core.pop("candidate_digest", None)
    return _canonical_digest(core)


def _blockers(
    git_snapshot: Mapping[str, Any],
    assets: Sequence[Mapping[str, Any]],
    gates: Sequence[Mapping[str, Any]],
) -> list[str]:
    blockers: list[str] = []
    if not git_snapshot.get("head"):
        blockers.append("candidate_git_commit_missing")
    if not git_snapshot.get("working_tree_clean"):
        blockers.append("candidate_working_tree_dirty")
    if any(
        item["verification_status"] == "missing"
        and item["required_for_release"]
        for item in assets
    ):
        blockers.append("required_asset_missing")
    if any(
        item["verification_status"] in {"checksum_mismatch", "size_mismatch"}
        for item in assets
    ):
        blockers.append("asset_integrity_mismatch")
    if any(
        item["required_for_release"]
        and item["verification_status"]
        in {
            "declared_digest_unverified",
            "present_directory_metadata_only",
            "present_unhashed",
            "manifest_verified_content_digest_unverified",
        }
        for item in assets
    ):
        blockers.append("required_asset_digest_not_verified")
    if any(
        item["asset_type"] == "model"
        and item["authorization_status"] == "pending_review"
        for item in assets
    ):
        blockers.append("model_authorization_pending_review")
    if any(
        item["asset_type"] == "dependency_manifest"
        and item["authorization_status"] == "not_assessed"
        for item in assets
    ):
        blockers.append("dependency_authorization_not_assessed")
    if any(
        item["asset_type"] == "data"
        and item["authorization_status"] != "approved_for_release"
        for item in assets
    ):
        blockers.append("material_data_not_authorized_for_release")
    if any(
        item["asset_type"] == "service"
        and item["verification_status"] == "configuration_bound_runtime_not_probed"
        for item in assets
    ):
        blockers.append("service_runtime_binding_not_probed")
    if any(not gate["source_release_bound"] for gate in gates):
        blockers.append("release_gates_not_candidate_bound")
    if any(gate["gate_id"] == "release_manifest" and not gate["all_linked_evidence_present"] for gate in gates):
        blockers.append("formal_release_manifest_missing")
    rollback_asset = next(
        (item for item in assets if item["asset_id"] == "rollback:previous-release"),
        None,
    )
    if rollback_asset is None or not bool(
        (rollback_asset.get("details") or {}).get("actual_rollback_verified")
    ):
        blockers.append("actual_rollback_not_verified")
    return blockers


def build_release_candidate_inventory(
    project_root: str | Path,
    *,
    hash_large_files: bool = False,
    max_auto_hash_bytes: int = DEFAULT_MAX_AUTO_HASH_BYTES,
    extra_verification_report_paths: Sequence[str | Path] | None = None,
) -> dict[str, Any]:
    """Build a non-official release-candidate inventory without formal release."""
    root = Path(project_root).expanduser().resolve()
    if not root.is_dir():
        raise Stage20ReleaseCandidateError("project_root_missing")
    generated_at = _utc_now()
    git_snapshot = _git_snapshot(root)
    source_component, source_assets = _source_component(
        root, git_snapshot, max_auto_hash_bytes=max_auto_hash_bytes
    )
    model_component, model_assets = _model_component(
        root,
        max_auto_hash_bytes=max_auto_hash_bytes,
        hash_large_files=hash_large_files,
    )
    data_component, data_assets = _data_component(
        root, max_auto_hash_bytes=max_auto_hash_bytes
    )
    runtime_component, runtime_assets = _runtime_and_dependencies(
        root, max_auto_hash_bytes=max_auto_hash_bytes
    )
    service_component, service_assets = _service_component(
        root, git_snapshot, max_auto_hash_bytes=max_auto_hash_bytes
    )
    verification_component, verification_assets = _verification_component(
        root,
        max_auto_hash_bytes=max_auto_hash_bytes,
        extra_report_paths=extra_verification_report_paths or (),
    )
    rollback_component, rollback_assets = _rollback_component(root)
    assets = [
        *source_assets,
        *model_assets,
        *data_assets,
        *runtime_assets,
        *service_assets,
        *verification_assets,
        *rollback_assets,
    ]
    gates = _gate_bindings(
        root, git_snapshot, max_auto_hash_bytes=max_auto_hash_bytes
    )
    head = git_snapshot.get("head")
    candidate_suffix = str(head or "nogit")[:12]
    candidate_id = (
        f"rc-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{candidate_suffix}"
    )
    type_counts = Counter(item["asset_type"] for item in assets)
    verify_counts = Counter(item["verification_status"] for item in assets)
    auth_counts = Counter(item["authorization_status"] for item in assets)
    missing_assets = [
        item["asset_id"]
        for item in assets
        if item["verification_status"] == "missing"
    ]
    required_missing_assets = [
        item["asset_id"]
        for item in assets
        if item["verification_status"] == "missing"
        and item["required_for_release"]
    ]
    blockers = _blockers(git_snapshot, assets, gates)
    inventory: dict[str, Any] = {
        "schema_version": INVENTORY_SCHEMA,
        "generated_at": generated_at,
        "candidate_kind": CANDIDATE_KIND,
        "candidate_id": candidate_id,
        "official": False,
        "release_manifest": False,
        "release_ready": False,
        "status": "wp2_candidate_binding_complete_release_blocked",
        "compatible_release_manifest_schema": RELEASE_SCHEMA,
        "git": {
            key: value for key, value in git_snapshot.items() if key != "entries"
        },
        "summary": {
            "asset_count": len(assets),
            "asset_type_counts": dict(sorted(type_counts.items())),
            "verification_status_counts": dict(sorted(verify_counts.items())),
            "authorization_status_counts": dict(sorted(auth_counts.items())),
            "release_eligible_asset_count": sum(
                bool(item["release_eligible"]) for item in assets
            ),
            "missing_asset_count": len(missing_assets),
            "required_missing_asset_count": len(required_missing_assets),
            "missing_asset_ids": missing_assets,
            "required_missing_asset_ids": required_missing_assets,
            "gate_count": len(gates),
            "candidate_release_eligible_gate_count": sum(
                bool(gate["candidate_release_eligible"]) for gate in gates
            ),
            "gates_with_all_linked_evidence_present": sum(
                bool(gate["all_linked_evidence_present"]) for gate in gates
            ),
            "blocker_count": len(blockers),
        },
        "assets": assets,
        "components": {
            "source_code": source_component,
            "model_assets": model_component,
            "data_assets": data_component,
            "runtime": runtime_component,
            "services": service_component,
            "verification": verification_component,
            "rollback": rollback_component,
        },
        "gates": gates,
        "blockers": blockers,
        "boundaries": {
            "formal_release_manifest_created": False,
            "formal_release_manifest_path_exists": (
                root / FORMAL_RELEASE_MANIFEST_REL
            ).is_file(),
            "production_models_modified": False,
            "production_services_modified": False,
            "holdout_modified": False,
            "external_data_downloaded": False,
            "training_started": False,
            "git_write_performed": False,
        },
    }
    inventory["candidate_digest"] = _candidate_digest(inventory)
    return inventory


def validate_release_candidate_inventory(
    inventory: Mapping[str, Any],
    *,
    root: str | Path | None = None,
    verify_files: bool = False,
) -> dict[str, Any]:
    """Validate candidate structure, digest, gates and optional file hashes."""
    errors: list[str] = []
    verified_files = 0
    project_root = Path(root).expanduser().resolve() if root is not None else None
    if not isinstance(inventory, Mapping):
        return {
            "schema_version": CHECK_SCHEMA,
            "ok": False,
            "errors": ["inventory must be an object"],
            "warnings": [],
            "checked_asset_count": 0,
            "verified_file_count": 0,
        }
    if inventory.get("schema_version") != INVENTORY_SCHEMA:
        errors.append(f"schema_version must equal {INVENTORY_SCHEMA}")
    if inventory.get("candidate_kind") != CANDIDATE_KIND:
        errors.append(f"candidate_kind must equal {CANDIDATE_KIND}")
    if inventory.get("official") is not False:
        errors.append("official must be false for a release candidate")
    if inventory.get("release_manifest") is not False:
        errors.append("release_manifest must be false for a release candidate")
    if not isinstance(inventory.get("release_ready"), bool):
        errors.append("release_ready must be boolean")
    assets = inventory.get("assets")
    if not isinstance(assets, list) or not assets:
        errors.append("assets must be a non-empty list")
        assets = []
    seen_ids: set[str] = set()
    for index, asset in enumerate(assets):
        prefix = f"assets[{index}]"
        if not isinstance(asset, Mapping):
            errors.append(f"{prefix} must be an object")
            continue
        for field in REQUIRED_ASSET_FIELDS:
            if field not in asset:
                errors.append(f"{prefix}.{field} is required")
        asset_id = str(asset.get("asset_id") or "")
        if not asset_id:
            errors.append(f"{prefix}.asset_id must not be empty")
        elif asset_id in seen_ids:
            errors.append(f"duplicate asset_id: {asset_id}")
        seen_ids.add(asset_id)
        if asset.get("asset_type") not in ASSET_TYPES:
            errors.append(f"{prefix}.asset_type is invalid")
        if asset.get("verification_status") not in VERIFICATION_STATUSES:
            errors.append(f"{prefix}.verification_status is invalid")
        if asset.get("authorization_status") not in AUTHORIZATION_STATUSES:
            errors.append(f"{prefix}.authorization_status is invalid")
        digest = asset.get("sha256")
        if digest is not None and not (
            isinstance(digest, str) and SHA256_RE.fullmatch(digest)
        ):
            errors.append(f"{prefix}.sha256 must be null or a lowercase SHA-256")
        path = asset.get("path")
        if path is not None and _safe_relative(path) is None:
            errors.append(f"{prefix}.path must be project-relative")
        if (
            asset.get("verification_status") in {"missing", "checksum_mismatch", "size_mismatch"}
            and asset.get("release_eligible") is not False
        ):
            errors.append(f"{prefix}.release_eligible must be false for failed assets")
        if (
            project_root is not None
            and verify_files
            and asset.get("digest_scope") == "file"
            and isinstance(path, str)
            and isinstance(digest, str)
        ):
            relative = _safe_relative(path)
            if relative is None:
                errors.append(f"{prefix}.path is outside project")
            else:
                candidate = project_root / relative
                if not candidate.is_file():
                    errors.append(f"{prefix}.path does not exist: {relative}")
                else:
                    actual_size = int(candidate.stat().st_size)
                    if asset.get("size") is not None and asset.get("size") != actual_size:
                        errors.append(f"{prefix}.size does not match {relative}")
                    actual_digest = _sha256_file(candidate)
                    if actual_digest != digest:
                        errors.append(f"{prefix}.sha256 does not match {relative}")
                    else:
                        verified_files += 1
    gates = inventory.get("gates")
    if not isinstance(gates, list) or len(gates) != len(GATE_DEFINITIONS):
        errors.append(f"gates must contain {len(GATE_DEFINITIONS)} entries")
        gates = []
    for index, gate in enumerate(gates):
        if not isinstance(gate, Mapping):
            errors.append(f"gates[{index}] must be an object")
            continue
        if not gate.get("gate_id") or not gate.get("title"):
            errors.append(f"gates[{index}] requires gate_id and title")
        evidence = gate.get("evidence")
        if not isinstance(evidence, list) or not evidence:
            errors.append(f"gates[{index}].evidence must be non-empty")
        if gate.get("candidate_release_eligible") is True and not gate.get("source_release_bound"):
            errors.append(
                f"gates[{index}] cannot be candidate eligible without release-bound evidence"
            )
    components = inventory.get("components")
    expected_components = (
        "source_code",
        "model_assets",
        "data_assets",
        "runtime",
        "services",
        "verification",
        "rollback",
    )
    if not isinstance(components, Mapping):
        errors.append("components must be an object")
    else:
        for name in expected_components:
            if not isinstance(components.get(name), Mapping):
                errors.append(f"components.{name} must be an object")
    source_asset = next(
        (
            item
            for item in assets
            if isinstance(item, Mapping)
            and item.get("asset_id") == "source:workspace"
        ),
        None,
    )
    source_component = (
        components.get("source_code") if isinstance(components, Mapping) else None
    )
    if isinstance(source_asset, Mapping) and isinstance(source_component, Mapping):
        source_files = source_component.get("files")
        if not isinstance(source_files, list) or not source_files:
            errors.append("components.source_code.files must be a non-empty list")
        else:
            canonical_files = []
            for index, item in enumerate(source_files):
                if not isinstance(item, Mapping):
                    errors.append(f"components.source_code.files[{index}] must be an object")
                    continue
                canonical_files.append({
                    "path": item.get("path"),
                    "sha256": item.get("sha256"),
                    "size": item.get("size"),
                    "git_state": item.get("git_state"),
                })
            source_manifest_digest = _canonical_digest(canonical_files)
            if source_asset.get("sha256") != source_manifest_digest:
                errors.append("source:workspace sha256 does not match source file manifest")
            if verify_files and project_root is not None:
                for index, item in enumerate(source_files):
                    if not isinstance(item, Mapping):
                        continue
                    relative = _safe_relative(item.get("path"))
                    if relative is None:
                        errors.append(
                            f"components.source_code.files[{index}].path is invalid"
                        )
                        continue
                    stored_digest = item.get("sha256")
                    candidate = project_root / relative
                    if not candidate.is_file():
                        if stored_digest is not None:
                            errors.append(
                                f"source file does not exist: {relative}"
                            )
                        continue
                    if isinstance(stored_digest, str) and SHA256_RE.fullmatch(stored_digest):
                        actual_digest = _sha256_file(candidate)
                        if actual_digest != stored_digest:
                            errors.append(f"source file sha256 does not match {relative}")
                        else:
                            verified_files += 1
    declared_digest = str(inventory.get("candidate_digest") or "")
    actual_digest = _candidate_digest(inventory)
    if not SHA256_RE.fullmatch(declared_digest) or declared_digest != actual_digest:
        errors.append("candidate_digest does not match inventory content")
    return {
        "schema_version": CHECK_SCHEMA,
        "ok": not errors,
        "errors": errors,
        "warnings": [],
        "checked_asset_count": len(assets),
        "verified_file_count": verified_files,
        "candidate_digest": actual_digest,
    }


def _render_design(inventory: Mapping[str, Any]) -> str:
    summary = inventory["summary"]
    git = inventory["git"]
    model_count = int(
        (inventory["components"].get("model_assets") or {}).get("asset_count", 0)
    )
    mcp_server_count = int(
        (inventory["components"].get("services") or {}).get("mcp_server_count", 0)
    )
    mcp_tool_count = int(
        (inventory["components"].get("services") or {}).get("mcp_tool_count", 0)
    )
    lines = [
        "# Stage 20 WP2：Release Candidate 资产绑定",
        "",
        f"生成时间：`{inventory['generated_at']}`。本清单是 `release_candidate`，"
        "不是正式 Release Manifest；`release_ready=false`。",
        "",
        "## 目标与边界",
        "",
        "本阶段把源码、模型、数据、运行依赖、服务、验证证据和回滚要求绑定到同一份候选清单，"
        "用于人工审查和后续门禁复验。清单允许明确记录缺失资产、待审核授权和未绑定证据，"
        "不会把这些状态改写为发布通过。",
        "",
        "| 项目 | Release Candidate | 正式 Release Manifest |",
        "| --- | --- | --- |",
        "| 用途 | 汇总待审核资产和阻断项 | 作为正式发布版本使用 |",
        "| `official` | `false` | `true` |",
        "| `release_manifest` | `false` | `true` |",
        "| 缺失资产 | 必须显式记录 | 不允许 |",
        "| 待审核授权 | 可以记录 | 不允许 |",
        "| 证据版本 | 可标记未绑定 | 必须绑定当前候选 |",
        "| 当前状态 | WP2 生成 | 尚未创建 |",
        "",
        "## 交付物",
        "",
        "| 文件 | 作用 |",
        "| --- | --- |",
        f"| `docs/release/stage20/{DESIGN_NAME}` | 设计、运行方式和发布转换条件 |",
        f"| `docs/release/stage20/{ASSET_SCHEMA_NAME}` | 候选清单字段和校验约束 |",
        f"| `docs/release/stage20/{INVENTORY_NAME}` | 当前工作区候选资产清单 |",
        "",
        "## 资产记录约定",
        "",
        "每项资产至少包含以下字段，字段定义与正式 Release Manifest 保持可映射关系：",
        "",
        "| 字段 | 含义 |",
        "| --- | --- |",
        "| `asset_id` | 资产在候选清单中的稳定标识 |",
        "| `asset_type` | 源码、模型、数据、依赖、运行时、服务、验证证据或回滚引用 |",
        "| `version` | Git Commit、上游 revision、数据集版本或内容摘要 |",
        "| `source` | 上游仓库、数据来源或仓库路径 |",
        "| `path` / `external_reference` | 项目相对路径或外部引用；缺失资产可以为空 |",
        "| `sha256` | 实际计算的 SHA-256；目录或不重算大文件时为空 |",
        "| `size` | 实际字节数；未知时为 `null` |",
        "| `verification_status` | `verified`、`missing`、`declared_digest_unverified` 等 |",
        "| `authorization_status` | 发布授权、仓库许可、仅本地审计或待审核 |",
        "| `evidence_reference` | 对应 Manifest、报告、配置或控制文件 |",
        "| `release_eligible` | 只有完整性和授权同时满足时为 `true` |",
        "",
        "缺失资产不会使用虚构路径或摘要，统一记录为：",
        "",
        "```json",
        '{"verification_status": "missing", "release_eligible": false}',
        "```",
        "",
        "## 当前候选状态",
        "",
        f"- 候选 ID：`{inventory['candidate_id']}`",
        f"- Git HEAD：`{git.get('head')}`；分支：`{git.get('branch')}`；"
        f"工作树干净：`{str(bool(git.get('working_tree_clean'))).lower()}`",
        f"- 资产总数：{summary['asset_count']}；"
        f"可直接进入发布的资产数：{summary['release_eligible_asset_count']}",
        f"- 缺失资产：{summary['missing_asset_count']}；"
        f"其中必需资产缺失：{summary['required_missing_asset_count']}",
        f"- {summary['gate_count']} 项门禁中已绑定当前候选并可达标："
        f"{summary['candidate_release_eligible_gate_count']}",
        f"- 候选摘要：`{inventory['candidate_digest']}`",
        "",
        "当前阻断项：",
        "",
    ]
    lines.extend(f"- `{item}`" for item in inventory["blockers"])
    if not inventory["blockers"]:
        lines.append("- 无")
    lines.extend([
        "",
        "## 组件范围",
        "",
        "| 组件 | 清单内容 | 说明 |",
        "| --- | --- | --- |",
        "| Source Code | Git Commit、工作树状态、源码与配置逐文件 SHA-256 | 脏工作树不会被当作正式发布版本 |",
        f"| Model Assets | {model_count} 项模型 Manifest、实际路径、版本、大小和可达摘要 | 目录型权重未做全量哈希时保持未验证 |",
        "| Data Assets | MP、JARVIS、Starrydata2、MatCurvs 数据 Manifest 与控制文件 | 外部数据保持仅本地审计状态 |",
        "| Runtime | Python、GPU 只读观测、依赖文件和公开配置样例 | 不读取本地密钥配置 |",
        f"| Services | {mcp_server_count} 个 MCP Server（{mcp_tool_count} 个工具）、Agent API、模型服务绑定 | WP2 不探测运行中服务 |",
        "| Verification | Stage 8、14–19 和 Stage 20 WP0/WP1 证据 | 历史证据不自动绑定当前候选 |",
        "| Rollback | 上一稳定版本、恢复步骤和真实回滚状态 | 当前没有正式上一版本，真实回滚未验证 |",
        "",
        "## 发布门禁证据绑定",
        "",
        "| 门禁 | 来源状态 | 证据存在 | 候选状态 |",
        "| --- | --- | --- | --- |",
    ])
    for gate in inventory["gates"]:
        lines.append(
            f"| {gate['title']} (`{gate['gate_id']}`) | `{gate['source_status']}` | "
            f"`{str(gate['all_linked_evidence_present']).lower()}` | "
            f"`{gate['candidate_verification_status']}` |"
        )
    lines.extend([
        "",
        "## 运行与校验",
        "",
        "生成 WP2 候选清单：",
        "",
        "```bash",
        "PY=\"${MATERIAL_AGENT_PYTHON:-.venv/bin/python}\"",
        "\"$PY\" scripts/run_stage20_wp2_audit.py --overwrite --json",
        "```",
        "",
        "需要同时重算大型模型文件内容摘要时增加 `--hash-large-files`。默认会计算小文件摘要，"
        "对大型模型权重记录声明摘要和实际大小，并保持未验证状态，避免批量读取数十 GB 权重。",
        "",
        "候选清单包含 `candidate_digest`，用于检测字段被改动：",
        "",
        "```bash",
        "\"$PY\" - <<'PY'",
        "import json",
        "from pathlib import Path",
        "from matcurvs_patch.runtime.stage20_release_candidate import validate_release_candidate_inventory",
        "path = Path('docs/release/stage20/release_candidate_inventory.json')",
        "check = validate_release_candidate_inventory(json.loads(path.read_text()), root='.', verify_files=True)",
        "print(json.dumps(check, ensure_ascii=False, indent=2))",
        "PY",
        "```",
        "",
        "## 转为正式发布的条件",
        "",
        "1. 源码改动按 Stage 边界审查并提交，工作树干净。",
        "2. 关键模型实际摘要、许可和运行配置完成人工确认。",
        "3. 外部材料数据的生产访问、训练和再分发边界完成授权审查。",
        "4. 12 项门禁形成与候选 Commit 和资产摘要一致的通过证据。",
        "5. 在目标环境完成真实版本回滚与恢复检查。",
        "6. 完成 WP7 最终评估并取得明确人工发布授权后，才创建正式 `data/release_manifest.json`。",
        "",
        "## 兼容关系",
        "",
        "候选 Schema 保留正式 Release Manifest 的核心概念：Git Commit、配置、模型、数据 Manifest、"
        "环境依赖、评估报告、已知问题和回滚目标。WP2 不创建正式 Manifest，也不修改现有业务、"
        "生产模型、服务、配置、数据库或 MatCurvs Train/Validation/Holdout。",
        "",
    ])
    return "\n".join(lines)


def _serialize_json(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def _write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _output_label(root: Path, path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(root).as_posix()
    except ValueError:
        return f"<external>/{resolved.name}"


def run_stage20_wp2_audit(
    project_root: str | Path,
    *,
    output_dir: str | Path | None = None,
    overwrite: bool = False,
    hash_large_files: bool = False,
    max_auto_hash_bytes: int = DEFAULT_MAX_AUTO_HASH_BYTES,
) -> dict[str, Any]:
    """Generate the WP2 schema, design document and candidate inventory."""
    root = Path(project_root).expanduser().resolve()
    if not root.is_dir():
        raise Stage20ReleaseCandidateError("project_root_missing")
    output = (
        Path(output_dir).expanduser().resolve()
        if output_dir is not None
        else root / DEFAULT_OUTPUT_DIR_REL
    )
    names = [DESIGN_NAME, ASSET_SCHEMA_NAME, INVENTORY_NAME]
    existing = [output / name for name in names if (output / name).exists()]
    if existing and not overwrite:
        raise Stage20ReleaseCandidateError(
            "stage20_wp2_output_exists:" + ",".join(path.name for path in existing)
        )
    if (root / FORMAL_RELEASE_MANIFEST_REL).exists():
        raise Stage20ReleaseCandidateError("formal_release_manifest_exists")

    schema = _asset_schema_document()
    inventory = build_release_candidate_inventory(
        root,
        hash_large_files=hash_large_files,
        max_auto_hash_bytes=max_auto_hash_bytes,
    )
    validation = validate_release_candidate_inventory(inventory, root=root)
    if not validation["ok"]:
        raise Stage20ReleaseCandidateError(
            "candidate_inventory_invalid:" + "; ".join(validation["errors"])
        )
    design = _render_design(inventory)
    _write_text(output / ASSET_SCHEMA_NAME, _serialize_json(schema))
    _write_text(output / INVENTORY_NAME, _serialize_json(inventory))
    _write_text(output / DESIGN_NAME, design)
    output_labels = {
        "design": _output_label(root, output / DESIGN_NAME),
        "asset_schema": _output_label(root, output / ASSET_SCHEMA_NAME),
        "candidate_inventory": _output_label(root, output / INVENTORY_NAME),
    }
    return {
        "schema_version": "mat-ai/stage20-wp2-audit-result/v1",
        "generated_at": inventory["generated_at"],
        "status": inventory["status"],
        "ok": True,
        "wp2_completed": True,
        "release_ready": False,
        "formal_release_manifest_created": False,
        "candidate_id": inventory["candidate_id"],
        "candidate_digest": inventory["candidate_digest"],
        "git_commit": inventory["git"].get("head"),
        "working_tree_clean": inventory["git"].get("working_tree_clean"),
        "summary": inventory["summary"],
        "blockers": inventory["blockers"],
        "outputs": output_labels,
        "validation": validation,
    }


__all__ = [
    "ASSET_SCHEMA_NAME",
    "ASSET_SCHEMA_VERSION",
    "CHECK_SCHEMA",
    "CANDIDATE_KIND",
    "DEFAULT_OUTPUT_DIR_REL",
    "DESIGN_NAME",
    "INVENTORY_NAME",
    "INVENTORY_SCHEMA",
    "Stage20ReleaseCandidateError",
    "build_release_candidate_inventory",
    "run_stage20_wp2_audit",
    "validate_release_candidate_inventory",
]
