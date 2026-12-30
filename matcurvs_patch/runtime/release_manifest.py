"""Versioned release records, file digests and executable rollback checks."""
from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
from typing import Any, Mapping


RELEASE_SCHEMA = "materials-agent/release-manifest/v1"
RELEASE_CHECK_SCHEMA = "materials-agent/release-check/v1"
ROLLBACK_PLAN_SCHEMA = "materials-agent/rollback-plan/v1"
GIT_COMMIT_RE = re.compile(r"^[0-9a-f]{7,64}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
KNOWN_ISSUE_SEVERITIES = frozenset({"low", "medium", "high", "critical"})


class ReleaseManifestError(ValueError):
    def __init__(self, code: str, detail: str) -> None:
        super().__init__(detail)
        self.code = code
        self.detail = detail


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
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
    return _sha256_bytes(encoded)


def _relative_path(root: Path, path: str | Path, *, label: str) -> tuple[Path, str]:
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = root / candidate
    resolved_root = root.resolve()
    resolved = candidate.resolve()
    if not resolved.is_relative_to(resolved_root):
        raise ReleaseManifestError(
            "path_outside_release_root",
            f"{label} must be inside {resolved_root}: {candidate}",
        )
    if not resolved.exists():
        raise ReleaseManifestError(
            "release_file_missing",
            f"{label} does not exist: {resolved}",
        )
    return resolved, resolved.relative_to(resolved_root).as_posix()


def _file_entry(root: Path, path: str | Path, *, label: str, name: str | None = None) -> dict[str, Any]:
    resolved, relative = _relative_path(root, path, label=label)
    if not resolved.is_file():
        raise ReleaseManifestError("release_file_invalid", f"{label} must be a file: {resolved}")
    return {
        "name": str(name or resolved.name),
        "path": relative,
        "sha256": _sha256_file(resolved),
    }


def _git_output(root: Path, args: Sequence[str]) -> tuple[int, str]:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return 1, ""
    return int(result.returncode), result.stdout.strip()


def _git_commit(root: Path) -> str:
    code, output = _git_output(root, ["rev-parse", "HEAD"])
    return output if code == 0 and GIT_COMMIT_RE.fullmatch(output) else ""


def _git_is_ancestor(root: Path, older: str, newer: str) -> bool:
    if not older or not newer:
        return False
    code, _ = _git_output(root, ["merge-base", "--is-ancestor", older, newer])
    return code == 0


def manifest_digest(manifest: Mapping[str, Any]) -> str:
    core = dict(manifest)
    core.pop("manifest_digest", None)
    return _canonical_digest(core)


def build_release_manifest(
    root: str | Path,
    *,
    release_id: str,
    config_path: str | Path,
    model_manifest_path: str | Path = "deploy/model_assets.manifest.json",
    data_manifest_paths: Sequence[str | Path] = (),
    evaluation_report_paths: Sequence[str | Path] = (),
    dependency_paths: Sequence[str | Path] = (),
    previous_manifest_path: str | Path | None = None,
    known_issues: Sequence[Mapping[str, Any]] = (),
    git_commit: str | None = None,
    config_version: str | None = None,
) -> dict[str, Any]:
    """Build a release record from existing files; never invent absent evidence."""
    project_root = Path(root).resolve()
    release_id = str(release_id or "").strip()
    if not release_id:
        raise ReleaseManifestError("release_id_missing", "release_id must not be empty")
    commit = str(git_commit or _git_commit(project_root)).strip().lower()
    if not GIT_COMMIT_RE.fullmatch(commit):
        raise ReleaseManifestError(
            "git_commit_missing",
            "release manifest requires a resolvable Git commit",
        )

    config = _file_entry(project_root, config_path, label="configuration", name="runtime_config")
    config["version"] = str(config_version or f"sha256:{config['sha256'][:16]}")

    models_resolved, _ = _relative_path(
        project_root,
        model_manifest_path,
        label="model manifest",
    )
    try:
        model_manifest = json.loads(models_resolved.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ReleaseManifestError("model_manifest_invalid", str(exc)) from exc
    models: list[dict[str, Any]] = []
    for asset in model_manifest.get("assets") or []:
        if not isinstance(asset, Mapping):
            continue
        paths = [str(item) for item in asset.get("paths") or [] if str(item)]
        models.append({
            "model_id": str(asset.get("id") or ""),
            "version": str(
                (asset.get("source") or {}).get("revision")
                or (asset.get("download") or {}).get("revision")
                or "declared"
            ),
            "sha256": asset.get("sha256"),
            "path": paths[0] if paths else None,
            "verification_status": "declared",
        })
    if not models:
        raise ReleaseManifestError("model_assets_missing", "model manifest contains no assets")

    data_manifests = [
        _file_entry(project_root, path, label="data manifest")
        for path in data_manifest_paths
    ]
    evaluation_reports = [
        _file_entry(project_root, path, label="evaluation report")
        for path in evaluation_report_paths
    ]
    dependencies = [
        _file_entry(project_root, path, label="dependency manifest")
        for path in dependency_paths
    ]

    issues: list[dict[str, Any]] = []
    for index, issue in enumerate(known_issues, 1):
        item = dict(issue)
        item["id"] = str(item.get("id") or f"known-issue-{index}")
        item["severity"] = str(item.get("severity") or "low").lower()
        item["description"] = str(item.get("description") or "").strip()
        item["workaround"] = str(item.get("workaround") or "").strip()
        issues.append(item)

    rollback: dict[str, Any] = {
        "target_release": None,
        "target_git_commit": None,
        "target_manifest": None,
        "executable": False,
        "validated": False,
        "steps": [
            "暂停新任务接收并等待运行中任务退出",
            "切回目标版本代码与配置",
            "按目标版本模型 SHA-256 恢复权重并运行完整性检查",
            "启动服务并完成 ready、核心验收和 Trace 检查",
        ],
    }
    if previous_manifest_path:
        previous_resolved, previous_relative = _relative_path(
            project_root,
            previous_manifest_path,
            label="previous release manifest",
        )
        try:
            previous = json.loads(previous_resolved.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ReleaseManifestError("rollback_manifest_invalid", str(exc)) from exc
        previous_check = validate_release_manifest(previous, root=project_root)
        previous_commit = str(previous.get("git_commit") or "")
        if not previous_check["ok"]:
            raise ReleaseManifestError(
                "rollback_manifest_invalid",
                "; ".join(previous_check["errors"]),
            )
        rollback.update({
            "target_release": previous.get("release_id"),
            "target_git_commit": previous_commit,
            "target_manifest": previous_relative,
            "executable": True,
            "validated": _git_is_ancestor(project_root, previous_commit, commit),
        })

    manifest = {
        "schema_version": RELEASE_SCHEMA,
        "release_id": release_id,
        "created_at": _utc_now(),
        "git_commit": commit,
        "configuration": config,
        "models": models,
        "data_manifests": data_manifests,
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "executable": Path(sys.executable).name,
            "dependencies": dependencies,
        },
        "evaluation_reports": evaluation_reports,
        "known_issues": issues,
        "rollback": rollback,
    }
    manifest["manifest_digest"] = manifest_digest(manifest)
    return manifest


def _validate_file_entry(
    entry: Any,
    *,
    label: str,
    root: Path | None,
    verify_files: bool,
    errors: list[str],
) -> None:
    if not isinstance(entry, dict):
        errors.append(f"{label} must be an object")
        return
    path = str(entry.get("path") or "")
    digest = str(entry.get("sha256") or "")
    if not SHA256_RE.fullmatch(digest):
        errors.append(f"{label}.sha256 must be a 64-character lowercase digest")
    if root is not None and verify_files:
        try:
            resolved, _ = _relative_path(root, path, label=label)
            if resolved.is_file() and _sha256_file(resolved) != digest:
                errors.append(f"{label}.sha256 does not match {path}")
        except ReleaseManifestError as exc:
            errors.append(f"{label}: {exc.detail}")


def _validate_model_entry(
    entry: Mapping[str, Any],
    *,
    label: str,
    root: Path | None,
    verify_files: bool,
    errors: list[str],
) -> None:
    digest = str(entry.get("sha256") or "")
    path = str(entry.get("path") or "").strip()
    if not path or not SHA256_RE.fullmatch(digest):
        return
    if root is None or not verify_files:
        return
    try:
        resolved, _ = _relative_path(root, path, label=f"{label}.path")
        if not resolved.is_file():
            errors.append(f"{label}.path must point to a model file for SHA-256 verification")
            return
        if _sha256_file(resolved) != digest:
            errors.append(f"{label}.sha256 does not match {path}")
    except ReleaseManifestError as exc:
        errors.append(f"{label}: {exc.detail}")


def validate_release_manifest(
    manifest: Mapping[str, Any],
    *,
    root: str | Path | None = None,
    verify_files: bool = False,
    require_rollback: bool = False,
    require_complete: bool = False,
    check_git: bool = False,
) -> dict[str, Any]:
    """Validate structure, immutable digest, evidence presence and rollback."""
    errors: list[str] = []
    warnings: list[str] = []
    if not isinstance(manifest, Mapping):
        return {
            "schema_version": RELEASE_CHECK_SCHEMA,
            "ok": False,
            "errors": ["manifest must be an object"],
            "warnings": [],
        }
    data = dict(manifest)
    project_root = Path(root).resolve() if root is not None else None
    if data.get("schema_version") != RELEASE_SCHEMA:
        errors.append(f"schema_version must equal {RELEASE_SCHEMA}")
    if not str(data.get("release_id") or "").strip():
        errors.append("release_id must not be empty")
    created_at = str(data.get("created_at") or "")
    try:
        datetime.fromisoformat(created_at.replace("Z", "+00:00"))
    except ValueError:
        errors.append("created_at must be an ISO-8601 timestamp")
    commit = str(data.get("git_commit") or "").lower()
    if not GIT_COMMIT_RE.fullmatch(commit):
        errors.append("git_commit must be a 7-64 character hexadecimal Git commit")
    elif check_git and project_root is not None:
        code, _ = _git_output(project_root, ["cat-file", "-e", f"{commit}^{{commit}}"])
        if code != 0:
            errors.append(f"git_commit does not exist in repository: {commit}")

    config = data.get("configuration")
    if not isinstance(config, dict):
        errors.append("configuration must be an object")
    else:
        if not str(config.get("version") or "").strip():
            errors.append("configuration.version must not be empty")
        _validate_file_entry(
            config,
            label="configuration",
            root=project_root,
            verify_files=verify_files,
            errors=errors,
        )

    models = data.get("models")
    if not isinstance(models, list) or not models:
        errors.append("models must contain at least one model asset")
    else:
        for index, model in enumerate(models):
            if not isinstance(model, dict) or not str(model.get("model_id") or "").strip():
                errors.append(f"models[{index}].model_id must not be empty")
                continue
            digest = str(model.get("sha256") or "")
            if not SHA256_RE.fullmatch(digest):
                message = f"models[{index}].sha256 is unavailable or invalid"
                (errors if require_complete else warnings).append(message)
            _validate_model_entry(
                model,
                label=f"models[{index}]",
                root=project_root,
                verify_files=verify_files,
                errors=errors,
            )

    for list_name in ("data_manifests", "evaluation_reports"):
        entries = data.get(list_name)
        if not isinstance(entries, list):
            errors.append(f"{list_name} must be a list")
            continue
        if not entries:
            message = f"{list_name} is empty"
            (errors if require_complete else warnings).append(message)
        for index, entry in enumerate(entries):
            _validate_file_entry(
                entry,
                label=f"{list_name}[{index}]",
                root=project_root,
                verify_files=verify_files,
                errors=errors,
            )

    environment = data.get("environment")
    if not isinstance(environment, dict):
        errors.append("environment must be an object")
    else:
        if not str(environment.get("python_version") or "").strip():
            errors.append("environment.python_version must not be empty")
        dependencies = environment.get("dependencies")
        if not isinstance(dependencies, list) or not dependencies:
            errors.append("environment.dependencies must contain dependency files")
        else:
            for index, entry in enumerate(dependencies):
                _validate_file_entry(
                    entry,
                    label=f"environment.dependencies[{index}]",
                    root=project_root,
                    verify_files=verify_files,
                    errors=errors,
                )

    issues = data.get("known_issues")
    if not isinstance(issues, list):
        errors.append("known_issues must be a list")
    else:
        for index, issue in enumerate(issues):
            if not isinstance(issue, dict):
                errors.append(f"known_issues[{index}] must be an object")
                continue
            if str(issue.get("severity") or "") not in KNOWN_ISSUE_SEVERITIES:
                errors.append(f"known_issues[{index}].severity is invalid")
            if not str(issue.get("description") or "").strip():
                errors.append(f"known_issues[{index}].description must not be empty")

    rollback = data.get("rollback")
    if not isinstance(rollback, dict):
        errors.append("rollback must be an object")
    else:
        target_release = str(rollback.get("target_release") or "").strip()
        target_commit = str(rollback.get("target_git_commit") or "").lower()
        target_manifest = str(rollback.get("target_manifest") or "").strip()
        steps = rollback.get("steps")
        if not isinstance(steps, list) or not steps or not all(str(item).strip() for item in steps):
            errors.append("rollback.steps must contain executable instructions")
        missing_target = not target_release or not GIT_COMMIT_RE.fullmatch(target_commit)
        if missing_target:
            message = "rollback target release and Git commit are not recorded"
            (errors if require_rollback else warnings).append(message)
        if require_rollback:
            if not rollback.get("executable"):
                errors.append("rollback.executable must be true")
            if not rollback.get("validated"):
                errors.append("rollback.validated must be true")
            if not target_manifest:
                errors.append("rollback.target_manifest is required")
        if project_root is not None and target_manifest:
            try:
                target_resolved, _ = _relative_path(
                    project_root,
                    target_manifest,
                    label="rollback target manifest",
                )
                target_payload = json.loads(target_resolved.read_text(encoding="utf-8"))
                nested = validate_release_manifest(
                    target_payload,
                    root=project_root,
                    # The target release is checked against its own files only
                    # after switching commits. The current tree may legitimately
                    # contain newer versions of the same paths.
                    verify_files=False,
                    require_rollback=False,
                )
                if not nested["ok"]:
                    errors.extend(f"rollback target: {item}" for item in nested["errors"])
                if str(target_payload.get("git_commit") or "").lower() != target_commit:
                    errors.append("rollback target Git commit does not match target manifest")
                if check_git and not _git_is_ancestor(project_root, target_commit, commit):
                    errors.append("rollback target commit is not an ancestor of current commit")
            except (ReleaseManifestError, OSError, json.JSONDecodeError) as exc:
                errors.append(f"rollback target manifest: {exc}")

    declared_digest = str(data.get("manifest_digest") or "")
    actual_digest = manifest_digest(data)
    if not SHA256_RE.fullmatch(declared_digest) or declared_digest != actual_digest:
        errors.append("manifest_digest does not match manifest content")

    return {
        "schema_version": RELEASE_CHECK_SCHEMA,
        "ok": not errors,
        "errors": errors,
        "warnings": warnings,
        "release_id": data.get("release_id"),
        "git_commit": data.get("git_commit"),
        "manifest_digest": actual_digest,
        "checked": {
            "files": bool(verify_files),
            "rollback": bool(require_rollback),
            "complete": bool(require_complete),
            "git": bool(check_git),
        },
    }


def build_rollback_plan(
    manifest_path: str | Path,
    *,
    root: str | Path = ".",
    deployment_mode: str = "dual",
    verify_files: bool = True,
) -> dict[str, Any]:
    """Validate a release and produce an executable, read-only rollback plan.

    The function never switches branches or stops services. It validates the
    current release, its recorded rollback target and Git ancestry, then emits
    ordered commands for an operator.
    """
    project_root = Path(root).resolve()
    mode = str(deployment_mode or "").strip().lower()
    if mode not in {"local", "api", "dual"}:
        raise ReleaseManifestError(
            "rollback_deployment_mode_invalid",
            "deployment_mode must be local, api, or dual",
        )
    try:
        source, source_relative = _relative_path(
            project_root,
            manifest_path,
            label="release manifest",
        )
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (ReleaseManifestError, OSError, json.JSONDecodeError) as exc:
        detail = getattr(exc, "detail", str(exc))
        return {
            "schema_version": ROLLBACK_PLAN_SCHEMA,
            "ok": False,
            "errors": [str(detail)],
            "warnings": [],
            "mode": "plan_only",
        }
    if not isinstance(payload, dict):
        return {
            "schema_version": ROLLBACK_PLAN_SCHEMA,
            "ok": False,
            "errors": ["release manifest must be an object"],
            "warnings": [],
            "mode": "plan_only",
        }

    check = validate_release_manifest(
        payload,
        root=project_root,
        verify_files=verify_files,
        require_rollback=True,
        check_git=True,
    )
    if not check.get("ok"):
        return {
            "schema_version": ROLLBACK_PLAN_SCHEMA,
            "ok": False,
            "errors": list(check.get("errors") or []),
            "warnings": list(check.get("warnings") or []),
            "mode": "plan_only",
            "source_manifest": source_relative,
        }

    rollback = payload.get("rollback") or {}
    target_manifest = str(rollback.get("target_manifest") or "")
    target_commit = str(rollback.get("target_git_commit") or "").lower()
    target_release = str(rollback.get("target_release") or "")
    target_path = project_root / target_manifest
    try:
        target_payload = json.loads(target_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {
            "schema_version": ROLLBACK_PLAN_SCHEMA,
            "ok": False,
            "errors": [f"rollback target manifest unreadable: {exc}"],
            "warnings": list(check.get("warnings") or []),
            "mode": "plan_only",
            "source_manifest": source_relative,
        }
    if (
        str(target_payload.get("release_id") or "") != target_release
        or str(target_payload.get("git_commit") or "").lower() != target_commit
    ):
        return {
            "schema_version": ROLLBACK_PLAN_SCHEMA,
            "ok": False,
            "errors": ["rollback target metadata does not match target manifest"],
            "warnings": list(check.get("warnings") or []),
            "mode": "plan_only",
            "source_manifest": source_relative,
        }

    dirty_code, dirty_output = _git_output(project_root, ["status", "--porcelain"])
    working_tree_clean = dirty_code == 0 and not dirty_output
    warnings = list(check.get("warnings") or [])
    if not working_tree_clean:
        warnings.append(
            "working tree has uncommitted changes; commit, stash, or back them up before switching commits"
        )
    commands = [
        "./scripts/local_stack.sh stop",
        f"git switch --detach {target_commit}",
        (
            '"${MATERIAL_AGENT_PYTHON:-python}" scripts/verify_release_manifest.py '
            f'--input {target_manifest} --root . --verify-files --check-git --json'
        ),
        f"./scripts/local_stack.sh start {mode}",
        "./scripts/local_stack.sh check-http",
        '"${MATERIAL_AGENT_PYTHON:-python}" scripts/check_agent_readiness.py',
    ]
    return {
        "schema_version": ROLLBACK_PLAN_SCHEMA,
        "ok": True,
        "errors": [],
        "warnings": warnings,
        "mode": "plan_only",
        "source_manifest": source_relative,
        "current_release": payload.get("release_id"),
        "current_git_commit": payload.get("git_commit"),
        "target_release": target_release,
        "target_git_commit": target_commit,
        "target_manifest": target_manifest,
        "deployment_mode": mode,
        "working_tree_clean": working_tree_clean,
        "commands": commands,
    }
