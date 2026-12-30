"""Stage 20 WP4.1 isolated-environment preflight and preparation.

This module prepares only a disjoint runtime boundary for an isolated
rollback. It never starts or stops production services, never switches the
production Git checkout, and never creates a formal release manifest.
"""
from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
from typing import Any

from matcurvs_patch.runtime.stage20_wp4_rollback import (
    AUDIT_SCHEMA,
    ISOLATION_SCHEMA,
    REQUIRED_ISOLATED_PATHS,
    _inspect_candidate_inventory,
    _inspect_local_stack,
    _load_release_manifest,
    _mcp_registry,
    _path_is_within,
    _sha256_file,
)


ISOLATION_PLAN_SCHEMA = "mat-ai/stage20-wp4-isolation-preflight/v1"
ISOLATION_PREPARE_SCHEMA = "mat-ai/stage20-wp4-isolation-prepare/v1"
DEFAULT_ISOLATION_MANIFEST_REL = Path("data/runtime/wp4/isolation_manifest.json")
DEFAULT_PORT_BASE = 18000
PRODUCTION_FIXED_PORTS = frozenset({8080, 8090, 8091, *range(8103, 8110)})
MAX_PORT = 65535


class Stage20WP4IsolationError(RuntimeError):
    """Raised when an isolation plan cannot be produced safely."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _canonical_digest(value: Any) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return _sha256_bytes(encoded)


def _read_json(path: Path) -> tuple[Any | None, str | None]:
    if not path.is_file():
        return None, "file_missing"
    try:
        return json.loads(path.read_text(encoding="utf-8")), None
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"{type(exc).__name__}: {exc}"


def _run_git(root: Path, *args: str, input_bytes: bytes | None = None) -> tuple[int, bytes, bytes]:
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=root,
            input=input_bytes,
            capture_output=True,
            timeout=120,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return 1, b"", str(exc).encode("utf-8", errors="replace")
    return completed.returncode, completed.stdout, completed.stderr


def _git_state(root: Path) -> dict[str, Any]:
    head_code, head_raw, _ = _run_git(root, "rev-parse", "--verify", "HEAD")
    branch_code, branch_raw, _ = _run_git(root, "rev-parse", "--abbrev-ref", "HEAD")
    status_code, status_raw, _ = _run_git(
        root,
        "status",
        "--porcelain=v1",
        "--untracked-files=all",
    )
    head = head_raw.decode("utf-8", errors="replace").strip() if head_code == 0 else None
    branch = branch_raw.decode("utf-8", errors="replace").strip() if branch_code == 0 else None
    entries = [line for line in status_raw.decode("utf-8", errors="replace").splitlines() if line]
    return {
        "available": head_code == 0 and status_code == 0,
        "head": head,
        "branch": branch or None,
        "working_tree_clean": status_code == 0 and not entries,
        "status_entry_count": len(entries),
    }


def _port_is_available(port: int) -> bool:
    if type(port) is not int or not 1024 <= port <= MAX_PORT:
        return False
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def _allocate_port(start: int, reserved: set[int], used: set[int]) -> int:
    candidate = max(1024, start)
    while candidate <= MAX_PORT:
        if candidate not in reserved and candidate not in used and _port_is_available(candidate):
            used.add(candidate)
            return candidate
        candidate += 1
    raise Stage20WP4IsolationError("isolated_port_range_exhausted")


def allocate_isolated_ports(
    registry: Mapping[str, Any],
    *,
    port_base: int = DEFAULT_PORT_BASE,
) -> dict[str, int]:
    """Allocate free non-production ports for API, MCP and optional model runtime."""
    production_ports = set(PRODUCTION_FIXED_PORTS)
    production_ports.update(
        int(port)
        for port in registry.get("ports", [])
        if type(port) is int and port > 0
    )
    raw_servers = registry.get("servers", [])
    if isinstance(raw_servers, (list, tuple)):
        production_ports.update(
            int(server["port"])
            for server in raw_servers
            if isinstance(server, Mapping)
            and type(server.get("port")) is int
            and int(server["port"]) > 0
        )

    server_names = registry.get("server_names", [])
    if not isinstance(server_names, (list, tuple)):
        server_names = []
    normalized_names = [
        name for name in server_names if isinstance(name, str) and name
    ]
    if not normalized_names and isinstance(raw_servers, (list, tuple)):
        normalized_names = [
            server["name"]
            for server in raw_servers
            if isinstance(server, Mapping)
            and isinstance(server.get("name"), str)
            and server["name"]
        ]
    server_names = list(dict.fromkeys(normalized_names))

    base = int(port_base)
    if not 1024 <= base <= MAX_PORT - 200:
        raise Stage20WP4IsolationError("invalid_port_base")
    used: set[int] = set()
    ports = {
        "agent_api": _allocate_port(base + 90, production_ports, used),
        "public_api": _allocate_port(base + 91, production_ports, used),
        "llama_server": _allocate_port(base + 80, production_ports, used),
    }
    offset = 103
    for name in server_names:
        ports[str(name)] = _allocate_port(base + offset, production_ports, used)
        offset += 1
    return ports


def _parse_git_tree(payload: bytes) -> list[dict[str, str]]:
    entries: list[dict[str, str]] = []
    for record in payload.split(b"\0"):
        if not record:
            continue
        meta, separator, raw_path = record.partition(b"\t")
        if not separator:
            continue
        mode, object_type, object_id = meta.decode("ascii", errors="replace").split(" ", 2)
        path = raw_path.decode("utf-8", errors="surrogateescape")
        entries.append(
            {
                "mode": mode,
                "type": object_type,
                "object_id": object_id,
                "path": path,
            }
        )
    return entries


def _git_blob_id(content: bytes) -> str:
    header = f"blob {len(content)}\0".encode("ascii")
    return hashlib.sha1(header + content).hexdigest()


def _allowed_runtime_prefixes() -> tuple[str, ...]:
    return (
        "data/",
        "models/",
        "training_runs/",
        "matcurvs_repo/",
        ".venv",
        "blobs/",
    )


def _safe_relative_path(raw: Any) -> Path | None:
    text = str(raw or "").strip()
    if not text:
        return None
    candidate = Path(text)
    if candidate.is_absolute() or any(part in {"", ".", ".."} for part in candidate.parts):
        return None
    return candidate


def _parent_contains_symlink(root: Path, relative: Path) -> bool:
    """Return whether an existing parent component below root is a symlink."""
    cursor = root
    for part in relative.parent.parts:
        cursor = cursor / part
        if cursor.is_symlink():
            return True
        if not cursor.exists():
            return False
    return False


def verify_workspace_commit(
    project_root: Path,
    workspace: Path,
    commit: str,
) -> dict[str, Any]:
    """Verify tracked files against a Git commit without changing either tree."""
    code, payload, error = _run_git(
        project_root,
        "ls-tree",
        "-r",
        "-z",
        "--full-tree",
        commit,
    )
    if code != 0:
        return {
            "commit": commit,
            "verified": False,
            "tracked_file_count": 0,
            "missing_paths": [],
            "mismatched_paths": [],
            "unexpected_source_paths": [],
            "git_error": error.decode("utf-8", errors="replace").strip(),
        }
    entries = [item for item in _parse_git_tree(payload) if item["type"] == "blob"]
    tracked = {item["path"] for item in entries}
    missing: list[str] = []
    mismatched: list[str] = []
    for item in entries:
        path = workspace / item["path"]
        if not path.exists() and not path.is_symlink():
            missing.append(item["path"])
            continue
        try:
            if item["mode"] == "120000":
                content = os.readlink(path).encode("utf-8", errors="surrogateescape")
            else:
                content = path.read_bytes()
        except OSError:
            missing.append(item["path"])
            continue
        if _git_blob_id(content) != item["object_id"]:
            mismatched.append(item["path"])

    allowed = _allowed_runtime_prefixes()
    unexpected: list[str] = []
    if workspace.is_dir():
        for path in workspace.rglob("*"):
            if not path.is_file() and not path.is_symlink():
                continue
            relative = path.relative_to(workspace).as_posix()
            if relative in tracked:
                continue
            if any(relative == prefix or relative.startswith(prefix) for prefix in allowed):
                continue
            if "__pycache__/" in relative or relative.startswith(".pytest_cache/"):
                continue
            unexpected.append(relative)
            if len(unexpected) >= 50:
                break
    return {
        "commit": commit,
        "verified": not missing and not mismatched and not unexpected,
        "tracked_file_count": len(entries),
        "missing_paths": sorted(missing)[:50],
        "mismatched_paths": sorted(mismatched)[:50],
        "unexpected_source_paths": sorted(unexpected),
        "git_error": None,
    }


def verify_manifest_assets(
    workspace: Path,
    manifest: Mapping[str, Any],
    *,
    trusted_source_root: str | Path | None = None,
) -> dict[str, Any]:
    """Verify configuration, data and model assets bound by a release manifest.

    Model files may be represented by a read-only staging symlink when the
    isolated workspace references an immutable model asset inside the release
    source tree. Configuration and data files must remain ordinary files inside
    the isolated workspace. Only an exact source-relative model target is
    accepted; arbitrary symlinks are rejected.
    """
    workspace_root = workspace.resolve()
    allowed_model_root = (
        Path(trusted_source_root).expanduser().resolve()
        if trusted_source_root is not None
        else None
    )
    checks: dict[str, Any] = {
        "configuration": {"checked": 0, "missing": [], "mismatched": [], "unsafe_links": []},
        "models": {"checked": 0, "missing": [], "mismatched": [], "unsafe_links": []},
        "data": {"checked": 0, "missing": [], "mismatched": [], "unsafe_links": []},
        "verified": False,
    }
    config = manifest.get("configuration")
    model_entries = manifest.get("models")
    data_entries = manifest.get("data_manifests")

    def check_entry(role: str, entry: Any) -> None:
        bucket = checks[role]
        if not isinstance(entry, Mapping):
            bucket["missing"].append("<invalid-entry>")
            return
        relative = str(entry.get("path") or "").strip()
        expected = str(entry.get("sha256") or "").lower()
        relative_path = _safe_relative_path(relative)
        if relative_path is None or not re.fullmatch(r"[0-9a-f]{64}", expected):
            bucket["missing"].append(relative or "<missing-path>")
            return
        bucket["checked"] += 1
        lexical = workspace_root / relative_path
        if _parent_contains_symlink(workspace_root, relative_path):
            bucket["unsafe_links"].append(relative)
            bucket["missing"].append(relative)
            return
        path = lexical
        if lexical.is_symlink():
            if role != "models" or allowed_model_root is None:
                bucket["unsafe_links"].append(relative)
                bucket["missing"].append(relative)
                return
            try:
                path = lexical.resolve(strict=True)
                expected_target = (allowed_model_root / relative_path).resolve(strict=True)
            except (OSError, RuntimeError):
                bucket["unsafe_links"].append(relative)
                bucket["missing"].append(relative)
                return
            if (
                path != expected_target
                or not _path_is_within(path, allowed_model_root)
                or not path.is_file()
            ):
                bucket["unsafe_links"].append(relative)
                bucket["missing"].append(relative)
                return
        else:
            try:
                path = lexical.resolve(strict=True)
            except (OSError, RuntimeError):
                bucket["missing"].append(relative)
                return
            if not _path_is_within(path, workspace_root) or not path.is_file():
                bucket["missing"].append(relative)
                return
        if _sha256_file(path) != expected:
            bucket["mismatched"].append(relative)

    check_entry("configuration", config)
    for entry in model_entries if isinstance(model_entries, list) else [model_entries]:
        check_entry("models", entry)
    for entry in data_entries if isinstance(data_entries, list) else [data_entries]:
        check_entry("data", entry)
    checks["verified"] = all(
        not checks[role]["missing"]
        and not checks[role]["mismatched"]
        and not checks[role]["unsafe_links"]
        for role in ("configuration", "models", "data")
    )
    return checks


def _manifest_summary(
    info: Mapping[str, Any],
    payload: Mapping[str, Any] | None,
) -> dict[str, Any]:
    fingerprints = info.get("fingerprints") if isinstance(info.get("fingerprints"), Mapping) else {}
    return {
        "path": info.get("path"),
        "exists": info.get("exists"),
        "valid": info.get("valid"),
        "release_id": fingerprints.get("release_id"),
        "git_commit": fingerprints.get("git_commit"),
        "manifest_digest": fingerprints.get("manifest_digest"),
        "configuration_sha256": fingerprints.get("configuration_sha256"),
        "model_sha256_count": len(fingerprints.get("model_sha256s") or []),
        "data_manifest_sha256_count": len(fingerprints.get("data_manifest_sha256s") or []),
        "loaded": isinstance(payload, Mapping),
    }


def _workspace_check(
    project_root: Path,
    workspace: Path | None,
    *,
    label: str,
    manifest: Mapping[str, Any] | None,
    blockers: list[str],
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "label": label,
        "provided": workspace is not None,
        "exists": False,
        "disjoint_from_project": False,
        "commit_check": None,
        "asset_check": None,
        "verified": False,
    }
    if workspace is None:
        blockers.append(f"{label}_workspace_missing")
        return result
    resolved = workspace.expanduser().resolve()
    result["exists"] = resolved.is_dir()
    result["disjoint_from_project"] = not _path_is_within(resolved, project_root)
    if not result["exists"]:
        blockers.append(f"{label}_workspace_missing")
    if not result["disjoint_from_project"]:
        blockers.append(f"{label}_workspace_not_disjoint")
    if not result["exists"] or not result["disjoint_from_project"] or not isinstance(manifest, Mapping):
        return result
    commit = str(manifest.get("git_commit") or "")
    result["commit_check"] = verify_workspace_commit(project_root, resolved, commit)
    result["asset_check"] = verify_manifest_assets(
        resolved,
        manifest,
        trusted_source_root=project_root,
    )
    result["verified"] = bool(
        result["commit_check"].get("verified") and result["asset_check"].get("verified")
    )
    if not result["commit_check"].get("verified"):
        blockers.append(f"{label}_workspace_commit_mismatch")
    if not result["asset_check"].get("verified"):
        blockers.append(f"{label}_workspace_asset_mismatch")
    return result


def _common_manifest_blockers(
    current_info: Mapping[str, Any],
    current_payload: Mapping[str, Any] | None,
    previous_info: Mapping[str, Any] | None = None,
    previous_payload: Mapping[str, Any] | None = None,
) -> list[str]:
    blockers: list[str] = []
    if not current_info.get("valid"):
        blockers.append(
            "formal_release_manifest_invalid"
            if current_info.get("label") == "formal_release_manifest"
            else "current_release_manifest_invalid"
        )
    if previous_info is not None and not previous_info.get("valid"):
        blockers.append("previous_stable_release_invalid")
    if isinstance(current_payload, Mapping) and isinstance(previous_payload, Mapping):
        if (
            current_payload.get("release_id") == previous_payload.get("release_id")
            or current_payload.get("git_commit") == previous_payload.get("git_commit")
            or current_payload.get("manifest_digest") == previous_payload.get("manifest_digest")
        ):
            blockers.append("current_previous_release_not_distinct")
    return blockers


def run_stage20_wp4_isolation_preflight(
    project_root: str | Path,
    *,
    current_release_manifest: str | Path | None = None,
    previous_stable_manifest: str | Path | None = None,
    isolation_root: str | Path | None = None,
    v2_workspace: str | Path | None = None,
    v1_workspace: str | Path | None = None,
    port_base: int = DEFAULT_PORT_BASE,
) -> dict[str, Any]:
    """Inspect WP4.1 isolation prerequisites without changing production state."""
    root = Path(project_root).expanduser().resolve()
    if not root.is_dir():
        raise Stage20WP4IsolationError("project_root_missing")
    git = _git_state(root)
    registry = _mcp_registry(root)
    local_stack = _inspect_local_stack(root)
    candidate, candidate_blockers = _inspect_candidate_inventory(root)
    blockers: list[str] = list(candidate_blockers)
    if candidate.get("git_commit") and git.get("head") != candidate.get("git_commit"):
        blockers.append("candidate_git_commit_mismatch")
    if not git.get("working_tree_clean") or candidate.get("working_tree_clean") is False:
        blockers.append("candidate_workspace_dirty")

    current_value = current_release_manifest or "data/release_manifest.json"
    current_uses_formal = current_release_manifest is None
    current_info, current_blockers, current_payload = _load_release_manifest(
        root,
        current_value,
        label="formal_release_manifest" if current_uses_formal else "current_release_manifest",
        require_rollback=True,
    )
    blockers.extend(current_blockers)

    previous_value: str | Path | None = previous_stable_manifest
    if previous_value is None and isinstance(current_payload, Mapping):
        rollback = current_payload.get("rollback")
        if isinstance(rollback, Mapping) and isinstance(rollback.get("target_manifest"), str):
            previous_value = rollback["target_manifest"]
    previous_info, previous_blockers, previous_payload = _load_release_manifest(
        root,
        previous_value,
        label="previous_stable_release",
        require_rollback=False,
    )
    blockers.extend(previous_blockers)
    blockers.extend(
        _common_manifest_blockers(
            current_info,
            current_payload,
            previous_info,
            previous_payload,
        )
    )
    if isinstance(current_payload, Mapping) and isinstance(previous_payload, Mapping):
        previous_commit = str(previous_payload.get("git_commit") or "")
        current_commit = str(current_payload.get("git_commit") or "")
        if previous_commit and current_commit:
            code, _, _ = _run_git(root, "merge-base", "--is-ancestor", previous_commit, current_commit)
            if code != 0:
                blockers.append("previous_release_not_ancestor_of_current")

    if not local_stack.get("supports_builtin_isolation"):
        blockers.append("local_stack_isolation_unsupported")
    try:
        ports = allocate_isolated_ports(registry, port_base=port_base)
        port_plan_ok = True
    except Stage20WP4IsolationError as exc:
        ports = {}
        port_plan_ok = False
        blockers.append(str(exc))

    isolation: dict[str, Any] = {
        "provided": isolation_root is not None,
        "exists": False,
        "disjoint_from_project": False,
        "root_sha256": None,
        "ports": ports,
        "port_plan_ok": port_plan_ok,
        "required_paths": list(REQUIRED_ISOLATED_PATHS),
    }
    isolation_path: Path | None = None
    if isolation_root is not None:
        isolation_path = Path(isolation_root).expanduser().resolve()
        isolation["exists"] = isolation_path.is_dir()
        isolation["disjoint_from_project"] = not _path_is_within(isolation_path, root)
        isolation["root_sha256"] = _sha256_bytes(str(isolation_path).encode("utf-8"))
        if not isolation["exists"]:
            blockers.append("isolation_root_missing")
        if not isolation["disjoint_from_project"]:
            blockers.append("isolation_root_not_disjoint")
    else:
        blockers.append("isolation_root_missing")

    v2_check = _workspace_check(
        root,
        Path(v2_workspace) if v2_workspace is not None else None,
        label="v2",
        manifest=current_payload if isinstance(current_payload, Mapping) else None,
        blockers=blockers,
    )
    v1_check = _workspace_check(
        root,
        Path(v1_workspace) if v1_workspace is not None else None,
        label="v1",
        manifest=previous_payload if isinstance(previous_payload, Mapping) else None,
        blockers=blockers,
    )
    if v2_workspace is not None and v1_workspace is not None:
        v2_path = Path(v2_workspace).expanduser().resolve()
        v1_path = Path(v1_workspace).expanduser().resolve()
        if v2_path == v1_path or _path_is_within(v2_path, v1_path) or _path_is_within(v1_path, v2_path):
            blockers.append("release_workspaces_not_disjoint")
            v1_check["disjoint_from_v2"] = False
            v2_check["disjoint_from_v1"] = False
        else:
            v1_check["disjoint_from_v2"] = True
            v2_check["disjoint_from_v1"] = True

    infrastructure_blockers = {
        "local_stack_isolation_unsupported",
        "invalid_port_base",
        "isolated_port_range_exhausted",
        "isolation_root_missing",
        "isolation_root_not_disjoint",
    }
    blockers = list(dict.fromkeys(blockers))
    infrastructure_ready = not any(item in infrastructure_blockers for item in blockers)
    status = (
        "isolation_prerequisites_met"
        if not blockers
        else "isolation_prepared_with_version_blockers"
        if infrastructure_ready
        else "isolation_blocked"
    )
    return {
        "schema_version": ISOLATION_PLAN_SCHEMA,
        "status": status,
        "ok": True,
        "infrastructure_ready": infrastructure_ready,
        "rollback_prerequisites_met": not blockers,
        "production_state_modified": False,
        "generated_at": _utc_now(),
        "git": git,
        "candidate": {
            "candidate_id": candidate.get("candidate_id"),
            "candidate_digest": candidate.get("candidate_digest"),
            "git_commit": candidate.get("git_commit"),
            "working_tree_clean": candidate.get("working_tree_clean"),
        },
        "current_release": _manifest_summary(current_info, current_payload),
        "previous_stable_release": _manifest_summary(previous_info, previous_payload),
        "local_stack": local_stack,
        "isolation": isolation,
        "workspaces": {"v2": v2_check, "v1": v1_check},
        "blockers": blockers,
    }


def prepare_stage20_wp4_isolation_environment(
    project_root: str | Path,
    *,
    isolation_root: str | Path,
    manifest_output: str | Path | None = None,
    port_base: int = DEFAULT_PORT_BASE,
    v2_workspace: str | Path | None = None,
    v1_workspace: str | Path | None = None,
    current_release_manifest: str | Path | None = None,
    previous_stable_manifest: str | Path | None = None,
) -> dict[str, Any]:
    """Create an empty, disjoint WP4 runtime boundary and its local manifest."""
    root = Path(project_root).expanduser().resolve()
    isolation_path = Path(isolation_root).expanduser().resolve()
    if _path_is_within(isolation_path, root) or _path_is_within(root, isolation_path):
        raise Stage20WP4IsolationError("isolation_root_not_disjoint")
    if isolation_path.exists():
        if not isolation_path.is_dir():
            raise Stage20WP4IsolationError("isolation_root_not_directory")
        if any(isolation_path.iterdir()):
            raise Stage20WP4IsolationError("isolation_root_not_empty")
    else:
        isolation_path.mkdir(parents=True)

    registry = _mcp_registry(root)
    ports = allocate_isolated_ports(registry, port_base=port_base)
    for name in REQUIRED_ISOLATED_PATHS:
        (isolation_path / name).mkdir(parents=True, exist_ok=True)
    (isolation_path / "releases").mkdir(parents=True, exist_ok=True)

    isolation_id = f"wp4-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{os.getpid()}"
    payload: dict[str, Any] = {
        "schema_version": ISOLATION_SCHEMA,
        "isolation_id": isolation_id,
        "created_at": _utc_now(),
        "isolation_root": str(isolation_path),
        "ports": ports,
        "paths": {name: name for name in REQUIRED_ISOLATED_PATHS},
        "production_write_access": False,
        "runtime_profile": "isolated_deterministic_api_mcp",
        "service_ports": {
            "agent_api": "agent_api",
            "public_api": "public_api",
            "llama_server": "llama_server",
        },
    }
    if v2_workspace is not None:
        payload["releases"] = {
            "v2": str(Path(v2_workspace).expanduser().resolve()),
            "v1": str(Path(v1_workspace).expanduser().resolve()) if v1_workspace is not None else None,
        }
    manifest_rel = (
        Path(manifest_output).expanduser()
        if manifest_output is not None
        else DEFAULT_ISOLATION_MANIFEST_REL
    )
    if manifest_rel.is_absolute():
        try:
            manifest_abs = manifest_rel.resolve()
            manifest_abs.relative_to(root)
        except ValueError as exc:
            raise Stage20WP4IsolationError("isolation_manifest_outside_project") from exc
    else:
        manifest_abs = (root / manifest_rel).resolve()
        if not _path_is_within(manifest_abs, root):
            raise Stage20WP4IsolationError("isolation_manifest_outside_project")
    if manifest_abs == root or manifest_abs.is_dir():
        raise Stage20WP4IsolationError("isolation_manifest_invalid_path")
    manifest_abs.parent.mkdir(parents=True, exist_ok=True)
    manifest_abs.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    preflight = run_stage20_wp4_isolation_preflight(
        root,
        current_release_manifest=current_release_manifest,
        previous_stable_manifest=previous_stable_manifest,
        isolation_root=isolation_path,
        v2_workspace=v2_workspace,
        v1_workspace=v1_workspace,
        port_base=port_base,
    )
    return {
        "schema_version": ISOLATION_PREPARE_SCHEMA,
        "status": "isolation_environment_prepared",
        "ok": True,
        "isolation_id": isolation_id,
        "manifest_path": _safe_rel(root, manifest_abs),
        "manifest_sha256": _sha256_file(manifest_abs),
        "isolation_manifest_digest": _canonical_digest(payload),
        "production_state_modified": False,
        "preflight": preflight,
    }


def _safe_rel(root: Path, path: Path) -> str | None:
    try:
        return path.resolve().relative_to(root).as_posix()
    except ValueError:
        return None


__all__ = [
    "AUDIT_SCHEMA",
    "DEFAULT_ISOLATION_MANIFEST_REL",
    "ISOLATION_PLAN_SCHEMA",
    "ISOLATION_PREPARE_SCHEMA",
    "Stage20WP4IsolationError",
    "allocate_isolated_ports",
    "prepare_stage20_wp4_isolation_environment",
    "run_stage20_wp4_isolation_preflight",
    "verify_manifest_assets",
    "verify_workspace_commit",
]
