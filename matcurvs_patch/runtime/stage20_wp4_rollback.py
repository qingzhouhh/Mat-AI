"""Stage 20 WP4 isolated real-rollback audit and evidence validation.

The module is read-only with respect to production services, assets and the
MatCurvs Train/Validation/Holdout splits. A real rollback is considered
verified only when two distinct releases, an isolated environment, verified
logs and post-rollback health checks are all bound by SHA-256 evidence.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
from typing import Any

from matcurvs_patch.runtime.release_manifest import (
    validate_release_manifest,
)
from matcurvs_patch.runtime.stage20_release_candidate import INVENTORY_SCHEMA


AUDIT_SCHEMA = "mat-ai/stage20-wp4-isolation-readiness/v1"
VERIFICATION_SCHEMA = "mat-ai/stage20-wp4-real-rollback/v1"
ISOLATION_SCHEMA = "mat-ai/stage20-isolated-environment/v1"
CHECK_SCHEMA = "mat-ai/stage20-wp4-rollback-check/v1"

DEFAULT_OUTPUT_DIR_REL = Path("docs/release/stage20/wp4_rollback")
READINESS_MD_NAME = "ISOLATED_ROLLBACK_READINESS.md"
AUDIT_NAME = "wp4_isolation_readiness_audit.json"
VERIFICATION_NAME = "wp4_real_rollback_verification.json"
CONTRACT_NAME = "EXECUTION_EVIDENCE_CONTRACT.json"

CANDIDATE_INVENTORY_REL = Path("docs/release/stage20/release_candidate_inventory.json")
FORMAL_RELEASE_MANIFEST_REL = Path("data/release_manifest.json")
STAGE19_ROLLBACK_READINESS_REL = Path(
    "data/reports/stage19/stage19_rollback_readiness.json"
)
MCP_REGISTRY_REL = Path("deploy/mcp_registry.json")
LOCAL_STACK_REL = Path("scripts/local_stack.sh")

REQUIRED_ARTIFACT_ROLES = ("code", "model", "config", "data")
REQUIRED_LOG_KINDS = (
    "deployment",
    "switch",
    "rollback",
    "health_checks",
    "artifact_verification",
)
REQUIRED_HEALTH_PHASES = ("before_rollback", "after_rollback")
REQUIRED_ISOLATED_PATHS = ("runtime", "pids", "logs", "sockets", "data", "config")
REQUIRED_ROLLBACK_SEQUENCE = (
    "Version V2",
    "Health Check",
    "Rollback Trigger",
    "Version V1",
    "Health Check",
    "Artifact Verification",
)

PRODUCTION_AGENT_PORT = 8090
PRODUCTION_PUBLIC_API_PORT = 8091
FALLBACK_PRODUCTION_PORTS = frozenset({8080, 8090, 8091, *range(8103, 8110)})
FALLBACK_MCP_SERVERS = (
    "materials-literature",
    "materials-property",
    "materials-structure",
    "materials-calc",
    "materials-document",
    "matcurvs",
    "materials-eln",
)

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
GIT_COMMIT_RE = re.compile(r"^[0-9a-f]{7,64}$")

REQUIRED_EXECUTION_FIELDS = (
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
    "candidate_inventory_invalid": "WP2 候选资产清单无法解析或不是合法的 release_candidate。",
    "candidate_inventory_digest_mismatch": "WP2 候选资产清单摘要与内容不一致。",
    "candidate_workspace_dirty": "当前工作树不干净，不能作为可回滚版本的稳定指纹。",
    "candidate_git_commit_mismatch": "当前 Git HEAD 与 WP2 候选清单记录的 Commit 不一致。",
    "formal_release_manifest_missing": "当前版本的正式 Release Manifest 不存在。",
    "formal_release_manifest_invalid": "当前正式 Release Manifest 校验未通过。",
    "formal_release_manifest_required": "真实回滚只能使用项目根目录下的正式数据清单 data/release_manifest.json。",
    "current_release_manifest_missing": "指定的当前版本 Release Manifest 不存在。",
    "current_release_manifest_invalid": "指定的当前版本 Release Manifest 校验未通过。",
    "previous_stable_release_missing": "没有可核验的上一稳定版本 Manifest。",
    "previous_stable_release_invalid": "上一稳定版本 Manifest 校验未通过。",
    "rollback_target_manifest_mismatch": "当前 Release Manifest 记录的回滚目标与提供的上一版本 Manifest 不一致。",
    "current_previous_release_not_distinct": "当前版本与上一稳定版本没有区分度。",
    "previous_release_not_ancestor_of_current": "上一稳定版本的 Git Commit 不是当前版本的历史祖先。",
    "isolation_manifest_missing": "没有提供隔离测试环境清单，无法确认目录、端口和数据边界。",
    "isolation_manifest_invalid": "隔离测试环境清单无法解析或结构无效。",
    "isolation_root_missing": "隔离测试环境根目录不存在。",
    "isolation_root_not_disjoint": "隔离根目录与生产项目目录重叠，不能作为独立测试环境。",
    "isolation_ports_overlap_production": "隔离环境复用了生产端口。",
    "isolation_services_incomplete": "隔离环境没有为 Agent API 和全部 MCP Server 分配独立端口。",
    "isolation_paths_not_disjoint": "运行、日志或数据目录没有完全落在隔离根目录内。",
    "production_write_not_disabled": "隔离环境没有明确禁止写入生产数据。",
    "isolation_port_already_in_use": "隔离环境计划使用的端口当前已被占用。",
    "execution_report_missing": "没有提供 V2 到 V1 的真实回滚执行报告。",
    "execution_report_invalid": "真实回滚执行报告无法解析或不符合证据契约。",
    "execution_report_not_verified": "真实回滚执行报告没有标记为通过。",
    "execution_report_is_fixture": "执行报告仍标记为临时夹具，不能作为真实回滚。",
    "execution_report_production_modified": "执行报告显示生产状态被修改。",
    "execution_environment_not_isolated": "执行报告没有证明回滚发生在隔离环境。",
    "execution_version_mismatch": "执行报告中的 V2/V1 版本与两个 Release Manifest 不一致。",
    "execution_health_check_failed": "V2 切换前或 V1 回滚后的健康检查未通过。",
    "execution_api_mcp_failed": "回滚前后的 API 或 MCP 检查未通过。",
    "execution_artifact_fingerprint_incomplete": "两个版本的代码、模型、配置或数据摘要不完整。",
    "execution_artifact_fingerprint_mismatch": "执行报告中的资产摘要与 Release Manifest 不一致。",
    "execution_log_missing_or_invalid": "部署、切换、回滚、健康检查或产物校验日志缺失或哈希不匹配。",
    "execution_trace_missing": "真实回滚执行报告缺少 Trace ID。",
    "execution_failure_handling_missing": "执行报告没有记录恢复失败的处理步骤。",
}


class Stage20WP4RollbackError(RuntimeError):
    """Raised when WP4 cannot safely produce its audit outputs."""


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


def _read_json(path: Path) -> tuple[Any | None, str | None]:
    if not path.is_file():
        return None, "file_missing"
    try:
        return json.loads(path.read_text(encoding="utf-8")), None
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"{type(exc).__name__}: {exc}"


def _safe_project_relative(root: Path, value: str | Path | None) -> str | None:
    if value is None:
        return None
    raw = str(value).strip()
    if not raw:
        return None
    candidate = Path(raw).expanduser()
    resolved = candidate.resolve() if candidate.is_absolute() else (root / candidate).resolve()
    try:
        return resolved.relative_to(root).as_posix()
    except ValueError:
        return None


def _file_summary(root: Path, relative: str | Path) -> dict[str, Any]:
    rel = Path(relative).as_posix()
    path = root / rel
    if not path.is_file():
        return {"path": rel, "exists": False, "size": None, "sha256": None}
    try:
        return {
            "path": rel,
            "exists": True,
            "size": int(path.stat().st_size),
            "sha256": _sha256_file(path),
        }
    except OSError:
        return {"path": rel, "exists": False, "size": None, "sha256": None}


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


def _git_state(root: Path) -> dict[str, Any]:
    head_code, head_raw, _ = _run_git(root, "rev-parse", "--verify", "HEAD")
    branch_code, branch_raw, _ = _run_git(root, "rev-parse", "--abbrev-ref", "HEAD")
    status_code, status_raw, _ = _run_git(
        root,
        "status",
        "--porcelain=v1",
        "--untracked-files=all",
        "-z",
    )
    entries = _parse_porcelain_z(status_raw) if status_code == 0 else []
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
        "status_entry_count": len(entries),
    }


def _is_ancestor(root: Path, older: str, newer: str) -> bool:
    if not GIT_COMMIT_RE.fullmatch(older) or not GIT_COMMIT_RE.fullmatch(newer):
        return False
    code, _, _ = _run_git(root, "merge-base", "--is-ancestor", older, newer)
    return code == 0


def _candidate_digest(payload: Mapping[str, Any]) -> str:
    core = dict(payload)
    core.pop("candidate_digest", None)
    return _canonical_digest(core)


def _inspect_candidate_inventory(root: Path) -> tuple[dict[str, Any], list[str]]:
    rel = CANDIDATE_INVENTORY_REL.as_posix()
    path = root / CANDIDATE_INVENTORY_REL
    payload, error = _read_json(path)
    blockers: list[str] = []
    checks: dict[str, Any] = {
        "path": rel,
        "exists": path.is_file(),
        "loaded": isinstance(payload, Mapping),
        "load_error": error,
        "candidate_id": None,
        "candidate_digest": None,
        "candidate_digest_matches": False,
        "git_commit": None,
        "working_tree_clean": None,
        "source_snapshot_sha256": None,
    }
    if not path.is_file():
        return checks, ["candidate_inventory_missing"]
    if not isinstance(payload, Mapping):
        return checks, ["candidate_inventory_invalid"]

    data = dict(payload)
    valid_structure = bool(
        data.get("schema_version") == INVENTORY_SCHEMA
        and data.get("candidate_kind") == "release_candidate"
        and data.get("official") is False
        and data.get("release_manifest") is False
        and isinstance(data.get("candidate_id"), str)
        and data.get("candidate_id")
    )
    declared = data.get("candidate_digest")
    actual = _candidate_digest(data)
    digest_matches = bool(
        isinstance(declared, str)
        and SHA256_RE.fullmatch(declared)
        and declared == actual
    )
    git = data.get("git") if isinstance(data.get("git"), Mapping) else {}
    source_sha = None
    assets = data.get("assets")
    if isinstance(assets, list):
        for asset in assets:
            if (
                isinstance(asset, Mapping)
                and asset.get("asset_id") == "source:workspace"
                and isinstance(asset.get("sha256"), str)
                and SHA256_RE.fullmatch(str(asset.get("sha256")))
            ):
                source_sha = str(asset["sha256"])
                break
    checks.update({
        "candidate_id": data.get("candidate_id"),
        "candidate_digest": declared,
        "actual_digest": actual,
        "candidate_digest_matches": digest_matches,
        "git_commit": git.get("head"),
        "working_tree_clean": git.get("working_tree_clean"),
        "source_snapshot_sha256": source_sha,
        "candidate_kind": data.get("candidate_kind"),
        "official": data.get("official"),
        "release_manifest": data.get("release_manifest"),
    })
    if not valid_structure:
        blockers.append("candidate_inventory_invalid")
    if not digest_matches:
        blockers.append("candidate_inventory_digest_mismatch")
    return checks, blockers


def _manifest_fingerprints(payload: Mapping[str, Any]) -> dict[str, Any]:
    config = payload.get("configuration") if isinstance(payload.get("configuration"), Mapping) else {}
    models = payload.get("models") if isinstance(payload.get("models"), list) else []
    data_manifests = (
        payload.get("data_manifests")
        if isinstance(payload.get("data_manifests"), list)
        else []
    )
    evaluation_reports = (
        payload.get("evaluation_reports")
        if isinstance(payload.get("evaluation_reports"), list)
        else []
    )
    environment = (
        payload.get("environment")
        if isinstance(payload.get("environment"), Mapping)
        else {}
    )
    dependencies = (
        environment.get("dependencies")
        if isinstance(environment.get("dependencies"), list)
        else []
    )

    def hashes(entries: Sequence[Any]) -> list[str]:
        values: list[str] = []
        for entry in entries:
            if not isinstance(entry, Mapping):
                continue
            digest = entry.get("sha256")
            if isinstance(digest, str) and SHA256_RE.fullmatch(digest):
                values.append(digest)
        return sorted(dict.fromkeys(values))

    config_sha = config.get("sha256")
    return {
        "release_id": payload.get("release_id"),
        "git_commit": payload.get("git_commit"),
        "manifest_digest": payload.get("manifest_digest"),
        "configuration_sha256": config_sha
        if isinstance(config_sha, str) and SHA256_RE.fullmatch(config_sha)
        else None,
        "model_sha256s": hashes(models),
        "data_manifest_sha256s": hashes(data_manifests),
        "evaluation_report_sha256s": hashes(evaluation_reports),
        "dependency_sha256s": hashes(dependencies),
    }


def _load_release_manifest(
    root: Path,
    value: str | Path | None,
    *,
    label: str,
    require_rollback: bool,
) -> tuple[dict[str, Any], list[str], Mapping[str, Any] | None]:
    blockers: list[str] = []
    checks: dict[str, Any] = {
        "label": label,
        "path": None,
        "exists": False,
        "valid": False,
        "errors": [],
        "fingerprints": None,
    }
    if value is None:
        return checks, [f"{label}_missing"], None
    rel = _safe_project_relative(root, value)
    if rel is None:
        checks["errors"].append("path_outside_project_root")
        return checks, [f"{label}_invalid"], None
    path = root / rel
    payload, error = _read_json(path)
    checks["path"] = rel
    checks["exists"] = path.is_file()
    if not path.is_file():
        return checks, [f"{label}_missing"], None
    if not isinstance(payload, Mapping):
        checks["errors"].append(error or "manifest_not_object")
        return checks, [f"{label}_invalid"], None
    validation = validate_release_manifest(
        payload,
        root=root,
        verify_files=False,
        require_rollback=require_rollback,
        require_complete=True,
        check_git=True,
    )
    errors = list(validation.get("errors") or [])
    valid = bool(validation.get("ok"))
    checks.update({
        "valid": valid,
        "errors": errors,
        "warnings": list(validation.get("warnings") or []),
        "fingerprints": _manifest_fingerprints(payload),
    })
    if not valid:
        blockers.append(f"{label}_invalid")
    return checks, blockers, payload


def _stage19_previous_manifest_value(root: Path) -> str | None:
    payload, _ = _read_json(root / STAGE19_ROLLBACK_READINESS_REL)
    if not isinstance(payload, Mapping):
        return None
    previous = payload.get("previous_stable_release")
    if isinstance(previous, Mapping):
        for key in ("manifest_path", "path"):
            if isinstance(previous.get(key), str) and previous[key].strip():
                return previous[key]
    return None


def _mcp_registry(root: Path) -> dict[str, Any]:
    payload, error = _read_json(root / MCP_REGISTRY_REL)
    names: list[str] = []
    ports: list[int] = []
    if isinstance(payload, Mapping) and isinstance(payload.get("servers"), list):
        for server in payload["servers"]:
            if not isinstance(server, Mapping):
                continue
            name = server.get("name")
            port = server.get("port")
            if isinstance(name, str) and name:
                names.append(name)
            if isinstance(port, int):
                ports.append(port)
    return {
        "path": MCP_REGISTRY_REL.as_posix(),
        "exists": (root / MCP_REGISTRY_REL).is_file(),
        "load_error": error,
        "server_names": names or list(FALLBACK_MCP_SERVERS),
        "ports": ports or list(range(8103, 8110)),
    }


def _inspect_local_stack(root: Path) -> dict[str, Any]:
    path = root / LOCAL_STACK_REL
    if not path.is_file():
        return {
            "path": LOCAL_STACK_REL.as_posix(),
            "present": False,
            "fixed_runtime_paths": [],
            "fixed_ports": [],
            "supports_builtin_isolation": False,
        }
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        text = ""
    fixed_runtime_paths: set[str] = set()
    for match in re.finditer(r'"\$ROOT/([^"\s]+)"', text):
        value = match.group(1)
        if value.startswith(("data/runtime", "data/logs")):
            fixed_runtime_paths.add(value)
    stack_ports = [
        int(match.group(1))
        for match in re.finditer(r"\bstart_mcp\s+\S+\s+(\d+)\b", text)
    ]
    if re.search(r"--port\s+8090\b", text):
        stack_ports.append(PRODUCTION_AGENT_PORT)
    root_override = bool(
        re.search(r"MATERIAL_AGENT_(?:STACK_)?ROOT\b", text)
    )
    runtime_override = bool(
        re.search(r"MATERIAL_AGENT_(?:PID|LOG|RUNTIME|SOCKET)_(?:DIR|ROOT)\b", text)
    )
    mcp_port_override = bool(re.search(r"MATERIAL_AGENT_MCP_.*PORT", text))
    agent_port_override = bool(
        re.search(r"MATERIAL_AGENT_(?:AGENT|LOCAL)_PORT\b", text)
    )
    supports_builtin_isolation = bool(
        root_override
        and runtime_override
        and mcp_port_override
        and agent_port_override
        and not fixed_runtime_paths
        and not stack_ports
    )
    return {
        "path": LOCAL_STACK_REL.as_posix(),
        "present": True,
        "fixed_runtime_paths": sorted(fixed_runtime_paths),
        "fixed_ports": sorted(dict.fromkeys(stack_ports)),
        "root_override": root_override,
        "runtime_override": runtime_override,
        "mcp_port_override": mcp_port_override,
        "agent_port_override": agent_port_override,
        "supports_builtin_isolation": supports_builtin_isolation,
    }


def _path_is_within(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _validate_isolation_manifest(
    root: Path,
    value: str | Path | None,
    *,
    registry: Mapping[str, Any],
) -> tuple[dict[str, Any], list[str], dict[str, Any]]:
    context: dict[str, Any] = {
        "manifest_sha256": None,
        "manifest_rel": None,
        "isolation_root": None,
        "isolation_id": None,
    }
    blockers: list[str] = []
    checks: dict[str, Any] = {
        "path": None,
        "exists": False,
        "loaded": False,
        "schema_valid": False,
        "isolation_id": None,
        "isolation_root_sha256": None,
        "isolation_root_exists": False,
        "isolation_root_disjoint": False,
        "ports_disjoint_from_production": False,
        "services_bound": False,
        "paths_isolated": False,
        "production_write_disabled": False,
        "errors": [],
    }
    if value is None:
        blockers.append("isolation_manifest_missing")
        return checks, blockers, context
    rel = _safe_project_relative(root, value)
    if rel is None:
        checks["errors"].append("isolation_manifest_outside_project_root")
        blockers.append("isolation_manifest_invalid")
        return checks, blockers, context
    path = root / rel
    payload, error = _read_json(path)
    checks["path"] = rel
    checks["exists"] = path.is_file()
    context["manifest_rel"] = rel
    if not path.is_file():
        blockers.append("isolation_manifest_missing")
        return checks, blockers, context
    if not isinstance(payload, Mapping):
        checks["errors"].append(error or "isolation_manifest_not_object")
        blockers.append("isolation_manifest_invalid")
        return checks, blockers, context

    context["manifest_sha256"] = _sha256_file(path)
    checks["loaded"] = True
    schema_valid = bool(
        payload.get("schema_version") == ISOLATION_SCHEMA
        and isinstance(payload.get("isolation_id"), str)
        and payload.get("isolation_id")
        and isinstance(payload.get("isolation_root"), str)
        and payload.get("isolation_root")
        and isinstance(payload.get("ports"), Mapping)
        and isinstance(payload.get("paths"), Mapping)
    )
    checks["schema_valid"] = schema_valid
    if not schema_valid:
        checks["errors"].append("schema_incomplete")
        blockers.append("isolation_manifest_invalid")

    isolation_id = payload.get("isolation_id")
    context["isolation_id"] = isolation_id if isinstance(isolation_id, str) else None
    checks["isolation_id"] = context["isolation_id"]

    isolation_root: Path | None = None
    raw_root = payload.get("isolation_root")
    if isinstance(raw_root, str) and raw_root.strip():
        candidate = Path(raw_root).expanduser()
        isolation_root = candidate.resolve() if candidate.is_absolute() else (root / candidate).resolve()
        context["isolation_root"] = isolation_root
        checks["isolation_root_sha256"] = _sha256_bytes(str(isolation_root).encode("utf-8"))
        checks["isolation_root_exists"] = isolation_root.is_dir()
        disjoint = not _path_is_within(isolation_root, root) and not _path_is_within(root, isolation_root)
        checks["isolation_root_disjoint"] = disjoint
        if not checks["isolation_root_exists"]:
            blockers.append("isolation_root_missing")
        if not disjoint:
            blockers.append("isolation_root_not_disjoint")

    ports = payload.get("ports") if isinstance(payload.get("ports"), Mapping) else {}
    expected_services = {"agent_api", *registry.get("server_names", [])}
    resolved_ports: dict[str, int] = {}
    for name, port in ports.items():
        if isinstance(name, str) and type(port) is int:
            resolved_ports[name] = port
    production_ports = set(FALLBACK_PRODUCTION_PORTS)
    production_ports.update(
        port for port in registry.get("ports", []) if isinstance(port, int)
    )
    missing_services = sorted(expected_services - set(resolved_ports))
    duplicate_ports = len(set(resolved_ports.values())) != len(resolved_ports)
    overlap = sorted(production_ports.intersection(resolved_ports.values()))
    checks["service_count"] = len(resolved_ports)
    checks["ports"] = dict(sorted(resolved_ports.items()))
    checks["missing_services"] = missing_services
    checks["production_port_overlap"] = overlap
    checks["services_bound"] = bool(not missing_services and not duplicate_ports)
    checks["ports_disjoint_from_production"] = not overlap
    if missing_services or duplicate_ports:
        blockers.append("isolation_services_incomplete")
    if overlap:
        blockers.append("isolation_ports_overlap_production")

    isolated_paths = payload.get("paths") if isinstance(payload.get("paths"), Mapping) else {}
    paths_isolated = bool(isolation_root is not None and isolation_root.exists())
    isolated_path_summary: dict[str, bool] = {}
    for name in REQUIRED_ISOLATED_PATHS:
        raw_path = isolated_paths.get(name)
        if not isinstance(raw_path, str) or not raw_path.strip() or isolation_root is None:
            isolated_path_summary[name] = False
            paths_isolated = False
            continue
        candidate = Path(raw_path).expanduser()
        resolved = candidate.resolve() if candidate.is_absolute() else (isolation_root / candidate).resolve()
        inside_isolation = _path_is_within(resolved, isolation_root)
        outside_production = not _path_is_within(resolved, root)
        isolated_path_summary[name] = bool(inside_isolation and outside_production)
        paths_isolated = paths_isolated and isolated_path_summary[name]
    checks["required_paths"] = isolated_path_summary
    checks["paths_isolated"] = paths_isolated
    if not paths_isolated:
        blockers.append("isolation_paths_not_disjoint")

    production_write_disabled = payload.get("production_write_access") is False
    checks["production_write_disabled"] = production_write_disabled
    if not production_write_disabled:
        blockers.append("production_write_not_disabled")

    blockers = list(dict.fromkeys(blockers))
    checks["blocking_findings"] = blockers
    checks["ready"] = not blockers
    return checks, blockers, context


def _pass_flag(value: Any) -> bool:
    return bool(
        value is True
        or (
            isinstance(value, Mapping)
            and (value.get("passed") is True or value.get("ok") is True)
            and int(value.get("failed_count") or 0) == 0
        )
    )


def _health_phase_ok(value: Any) -> bool:
    if not isinstance(value, Mapping):
        return False
    if value.get("passed") is False or value.get("ok") is False:
        return False
    failed = value.get("failed_count")
    count = value.get("check_count")
    if isinstance(failed, int) and failed != 0:
        return False
    if isinstance(count, int) and count <= 0:
        return False
    return _pass_flag(value) or (
        failed == 0 and isinstance(count, int) and count > 0
    )


def _collect_sha256_values(
    value: Any,
    *,
    location: str = "$",
) -> tuple[list[str], list[str]]:
    valid: list[str] = []
    invalid: list[str] = []
    if isinstance(value, Mapping):
        for key, item in value.items():
            child = f"{location}.{key}"
            if key == "sha256":
                if isinstance(item, str) and SHA256_RE.fullmatch(item):
                    valid.append(item)
                else:
                    invalid.append(child)
            else:
                child_valid, child_invalid = _collect_sha256_values(item, location=child)
                valid.extend(child_valid)
                invalid.extend(child_invalid)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            child_valid, child_invalid = _collect_sha256_values(
                item, location=f"{location}[{index}]"
            )
            valid.extend(child_valid)
            invalid.extend(child_invalid)
    return sorted(dict.fromkeys(valid)), invalid


def _extract_git_commits(value: Any) -> list[str]:
    commits: list[str] = []
    if isinstance(value, Mapping):
        for key, item in value.items():
            if key == "git_commit" and isinstance(item, str) and GIT_COMMIT_RE.fullmatch(item):
                commits.append(item)
            else:
                commits.extend(_extract_git_commits(item))
    elif isinstance(value, list):
        for item in value:
            commits.extend(_extract_git_commits(item))
    return sorted(dict.fromkeys(commits))


def _resolve_log_path(
    root: Path,
    isolation_root: Path | None,
    raw_path: str,
) -> tuple[Path | None, str | None]:
    candidate = Path(raw_path).expanduser()
    if candidate.is_absolute():
        resolved = candidate.resolve()
    elif isolation_root is not None:
        resolved = (isolation_root / candidate).resolve()
    else:
        resolved = (root / candidate).resolve()
    if not resolved.is_file():
        return resolved, "file_missing"
    return resolved, None


def _validate_logs(
    root: Path,
    value: Any,
    *,
    isolation_root: Path | None,
) -> tuple[dict[str, Any], list[str]]:
    checks: dict[str, Any] = {}
    blockers: list[str] = []
    if not isinstance(value, Mapping):
        return checks, ["execution_log_missing_or_invalid"]
    for kind in REQUIRED_LOG_KINDS:
        entry = value.get(kind)
        item: dict[str, Any] = {
            "present": isinstance(entry, Mapping),
            "verified": False,
            "sha256": None,
            "size": None,
        }
        if not isinstance(entry, Mapping):
            checks[kind] = item
            blockers.append("execution_log_missing_or_invalid")
            continue
        raw_path = entry.get("path")
        declared = entry.get("sha256")
        if not isinstance(raw_path, str) or not isinstance(declared, str) or not SHA256_RE.fullmatch(declared):
            checks[kind] = item
            blockers.append("execution_log_missing_or_invalid")
            continue
        resolved, error = _resolve_log_path(root, isolation_root, raw_path)
        if resolved is None or error is not None:
            checks[kind] = item
            blockers.append("execution_log_missing_or_invalid")
            continue
        in_isolation = bool(
            isolation_root is not None and _path_is_within(resolved, isolation_root)
        )
        outside_production = not _path_is_within(resolved, root)
        try:
            actual = _sha256_file(resolved)
            size = int(resolved.stat().st_size)
        except OSError:
            actual = None
            size = None
        verified = bool(
            actual == declared and in_isolation and outside_production
        )
        item.update({
            "verified": verified,
            "sha256": actual or declared,
            "size": size,
        })
        checks[kind] = item
        if not verified:
            blockers.append("execution_log_missing_or_invalid")
    return checks, list(dict.fromkeys(blockers))


def _artifact_expected_hashes(fingerprints: Mapping[str, Any] | None) -> dict[str, set[str]]:
    if not isinstance(fingerprints, Mapping):
        return {role: set() for role in REQUIRED_ARTIFACT_ROLES}
    config_sha = fingerprints.get("configuration_sha256")
    return {
        "code": set(),
        "model": set(fingerprints.get("model_sha256s") or []),
        "config": {config_sha} if isinstance(config_sha, str) and config_sha else set(),
        "data": set(fingerprints.get("data_manifest_sha256s") or []),
    }


def _validate_artifacts(
    value: Any,
    *,
    current_fingerprints: Mapping[str, Any] | None,
    previous_fingerprints: Mapping[str, Any] | None,
) -> tuple[dict[str, Any], list[str]]:
    checks: dict[str, Any] = {}
    blockers: list[str] = []
    if not isinstance(value, Mapping):
        return checks, ["execution_artifact_fingerprint_incomplete"]
    current_expected = _artifact_expected_hashes(current_fingerprints)
    previous_expected = _artifact_expected_hashes(previous_fingerprints)
    for role in REQUIRED_ARTIFACT_ROLES:
        role_value = value.get(role)
        role_checks: dict[str, Any] = {
            "present": isinstance(role_value, Mapping),
            "before_hashes": [],
            "after_hashes": [],
            "verified": False,
        }
        if not isinstance(role_value, Mapping):
            checks[role] = role_checks
            blockers.append("execution_artifact_fingerprint_incomplete")
            continue
        before = role_value.get("before")
        after = role_value.get("after")
        before_valid, before_invalid = _collect_sha256_values(before, location=f"artifacts.{role}.before")
        after_valid, after_invalid = _collect_sha256_values(after, location=f"artifacts.{role}.after")
        role_checks.update({
            "before_hashes": before_valid,
            "after_hashes": after_valid,
            "invalid_hash_fields": before_invalid + after_invalid,
        })
        complete = bool(before_valid and after_valid and not before_invalid and not after_invalid)
        if not complete:
            blockers.append("execution_artifact_fingerprint_incomplete")
            checks[role] = role_checks
            continue

        expected_current = current_expected.get(role, set())
        expected_previous = previous_expected.get(role, set())
        matches_current = not expected_current or expected_current.issubset(set(before_valid))
        matches_previous = not expected_previous or expected_previous.issubset(set(after_valid))
        if role == "code":
            current_commit = (
                current_fingerprints.get("git_commit")
                if isinstance(current_fingerprints, Mapping)
                else None
            )
            previous_commit = (
                previous_fingerprints.get("git_commit")
                if isinstance(previous_fingerprints, Mapping)
                else None
            )
            before_commits = _extract_git_commits(before)
            after_commits = _extract_git_commits(after)
            matches_current = matches_current and bool(
                current_commit and current_commit in before_commits
            )
            matches_previous = matches_previous and bool(
                previous_commit and previous_commit in after_commits
            )
        role_checks["matches_current_manifest"] = matches_current
        role_checks["matches_previous_manifest"] = matches_previous
        role_checks["verified"] = bool(matches_current and matches_previous)
        if not role_checks["verified"]:
            blockers.append("execution_artifact_fingerprint_mismatch")
        checks[role] = role_checks
    return checks, list(dict.fromkeys(blockers))


def _validate_execution_report(
    root: Path,
    value: str | Path | None,
    *,
    current_candidate: Mapping[str, Any],
    isolation: Mapping[str, Any],
    isolation_context: Mapping[str, Any],
    current_manifest: Mapping[str, Any],
    current_payload: Mapping[str, Any] | None,
    previous_manifest: Mapping[str, Any],
    previous_payload: Mapping[str, Any] | None,
) -> tuple[dict[str, Any], list[str], dict[str, Any] | None]:
    checks: dict[str, Any] = {
        "path": None,
        "exists": False,
        "loaded": False,
        "verified": False,
        "errors": [],
    }
    if value is None:
        return checks, ["execution_report_missing"], None
    rel = _safe_project_relative(root, value)
    if rel is None:
        checks["errors"].append("execution_report_outside_project_root")
        return checks, ["execution_report_invalid"], None
    path = root / rel
    payload, error = _read_json(path)
    checks["path"] = rel
    checks["exists"] = path.is_file()
    if not path.is_file():
        return checks, ["execution_report_missing"], None
    if not isinstance(payload, Mapping):
        checks["errors"].append(error or "execution_report_not_object")
        return checks, ["execution_report_invalid"], None
    checks["loaded"] = True
    blockers: list[str] = []

    if payload.get("schema_version") != VERIFICATION_SCHEMA:
        checks["errors"].append("schema_version_mismatch")
        blockers.append("execution_report_invalid")
    if payload.get("status") not in {"verified", "passed"}:
        blockers.append("execution_report_not_verified")
    if payload.get("actual_rollback_verified") is not True:
        blockers.append("execution_report_not_verified")
    if payload.get("fixture_only") is not False:
        blockers.append("execution_report_is_fixture")
    if payload.get("mode") not in {"isolated_real", "isolated_real_rollback"}:
        blockers.append("execution_report_not_verified")
    if payload.get("production_state_modified") is not False:
        blockers.append("execution_report_production_modified")

    missing_sections = [
        name for name in REQUIRED_EXECUTION_FIELDS if not payload.get(name)
    ]
    checks["missing_sections"] = missing_sections
    if missing_sections:
        blockers.append("execution_report_invalid")

    environment = payload.get("environment")
    isolated = bool(
        isinstance(environment, Mapping)
        and environment.get("isolated") is True
        and environment.get("production_modified") is not True
    )
    if isinstance(environment, Mapping) and isolation_context.get("manifest_sha256"):
        expected_manifest_sha = isolation_context["manifest_sha256"]
        declared_manifest_sha = environment.get("isolation_manifest_sha256")
        if declared_manifest_sha != expected_manifest_sha:
            isolated = False
            checks["errors"].append("isolation_manifest_sha256_mismatch")
        isolation_id = isolation_context.get("isolation_id")
        if isolation_id and environment.get("isolation_id") not in {None, isolation_id}:
            isolated = False
            checks["errors"].append("isolation_id_mismatch")
    if not isolated:
        blockers.append("execution_environment_not_isolated")

    current_fp = current_manifest.get("fingerprints")
    previous_fp = previous_manifest.get("fingerprints")
    current_release_id = (
        current_fp.get("release_id") if isinstance(current_fp, Mapping) else None
    )
    current_commit = (
        current_fp.get("git_commit") if isinstance(current_fp, Mapping) else None
    )
    current_digest = (
        current_fp.get("manifest_digest") if isinstance(current_fp, Mapping) else None
    )
    previous_release_id = (
        previous_fp.get("release_id") if isinstance(previous_fp, Mapping) else None
    )
    previous_commit = (
        previous_fp.get("git_commit") if isinstance(previous_fp, Mapping) else None
    )
    previous_digest = (
        previous_fp.get("manifest_digest") if isinstance(previous_fp, Mapping) else None
    )

    before_state = payload.get("before_state")
    after_state = payload.get("after_state")
    switch = payload.get("switch")
    rollback = payload.get("rollback")
    version_errors: list[str] = []
    if not isinstance(before_state, Mapping):
        version_errors.append("before_state_not_object")
    else:
        if before_state.get("release_id") != current_release_id:
            version_errors.append("before_state.release_id_mismatch")
        if before_state.get("git_commit") != current_commit:
            version_errors.append("before_state.git_commit_mismatch")
        if before_state.get("manifest_digest") != current_digest:
            version_errors.append("before_state.manifest_digest_mismatch")
    if not isinstance(after_state, Mapping):
        version_errors.append("after_state_not_object")
    else:
        if after_state.get("release_id") != previous_release_id:
            version_errors.append("after_state.release_id_mismatch")
        if after_state.get("git_commit") != previous_commit:
            version_errors.append("after_state.git_commit_mismatch")
        if after_state.get("manifest_digest") != previous_digest:
            version_errors.append("after_state.manifest_digest_mismatch")
        if not _pass_flag(after_state.get("artifact_verification_passed")):
            version_errors.append("after_state.artifact_verification_not_passed")
    if not isinstance(switch, Mapping):
        version_errors.append("switch_not_object")
    else:
        if switch.get("executed") is not True:
            version_errors.append("switch.not_executed")
        if switch.get("to_version") != current_release_id:
            version_errors.append("switch.to_version_mismatch")
        if switch.get("exit_code") not in {None, 0}:
            version_errors.append("switch.exit_code_nonzero")
    if not isinstance(rollback, Mapping):
        version_errors.append("rollback_not_object")
    else:
        if rollback.get("triggered") is not True:
            version_errors.append("rollback.not_triggered")
        if rollback.get("executed") is not True:
            version_errors.append("rollback.not_executed")
        if rollback.get("completed") is not True:
            version_errors.append("rollback.not_completed")
        if rollback.get("from_version") != current_release_id:
            version_errors.append("rollback.from_version_mismatch")
        if rollback.get("to_version") != previous_release_id:
            version_errors.append("rollback.to_version_mismatch")
        if rollback.get("exit_code") not in {None, 0}:
            version_errors.append("rollback.exit_code_nonzero")
    checks["version_errors"] = version_errors
    if version_errors:
        blockers.append("execution_version_mismatch")

    health = payload.get("health_checks")
    health_checks: dict[str, Any] = {}
    health_ok = bool(isinstance(health, Mapping) and _health_phase_ok(health))
    if isinstance(health, Mapping):
        for phase in REQUIRED_HEALTH_PHASES:
            phase_value = health.get(phase)
            phase_ok = _health_phase_ok(phase_value)
            api_ok = bool(
                isinstance(phase_value, Mapping) and _pass_flag(phase_value.get("api"))
            )
            mcp_ok = bool(
                isinstance(phase_value, Mapping) and _pass_flag(phase_value.get("mcp"))
            )
            health_checks[phase] = {
                "ok": phase_ok,
                "api": api_ok,
                "mcp": mcp_ok,
            }
            health_ok = health_ok and phase_ok and api_ok and mcp_ok
        health_checks.update({
            "passed": health_ok,
            "check_count": health.get("check_count"),
            "failed_count": health.get("failed_count"),
        })
    else:
        health_checks = {"passed": False, "check_count": 0, "failed_count": None}
    checks["health_checks"] = health_checks
    if not health_ok:
        blockers.append("execution_health_check_failed")
        blockers.append("execution_api_mcp_failed")

    artifact_checks, artifact_blockers = _validate_artifacts(
        payload.get("artifacts"),
        current_fingerprints=current_fp if isinstance(current_fp, Mapping) else None,
        previous_fingerprints=previous_fp if isinstance(previous_fp, Mapping) else None,
    )
    checks["artifacts"] = artifact_checks
    blockers.extend(artifact_blockers)

    log_checks, log_blockers = _validate_logs(
        root,
        payload.get("logs"),
        isolation_root=isolation_context.get("isolation_root"),
    )
    checks["logs"] = log_checks
    blockers.extend(log_blockers)

    raw_trace_ids = payload.get("trace_ids", payload.get("trace_id"))
    if isinstance(raw_trace_ids, str):
        trace_ids = [raw_trace_ids.strip()] if raw_trace_ids.strip() else []
    elif isinstance(raw_trace_ids, list):
        trace_ids = [
            item.strip()
            for item in raw_trace_ids
            if isinstance(item, str) and item.strip()
        ]
    else:
        trace_ids = []
    checks["trace_ids"] = trace_ids
    if not trace_ids:
        blockers.append("execution_trace_missing")

    failure_handling = payload.get("failure_handling")
    steps = (
        failure_handling.get("steps")
        if isinstance(failure_handling, Mapping)
        else None
    )
    failure_handling_ok = bool(
        isinstance(failure_handling, Mapping)
        and failure_handling.get("defined") is True
        and isinstance(steps, list)
        and steps
        and all(isinstance(item, str) and item.strip() for item in steps)
    )
    checks["failure_handling_defined"] = failure_handling_ok
    if not failure_handling_ok:
        blockers.append("execution_failure_handling_missing")

    if current_payload is None:
        blockers.append("formal_release_manifest_invalid")
    if previous_payload is None:
        blockers.append("previous_stable_release_invalid")
    blockers = list(dict.fromkeys(blockers))
    checks["errors"] = list(dict.fromkeys(checks.get("errors") or []))
    checks["blocking_findings"] = blockers
    checks["verified"] = not blockers

    sanitized: dict[str, Any] | None = None
    if not blockers:
        sanitized = {
            "schema_version": VERIFICATION_SCHEMA,
            "status": "verified",
            "mode": "isolated_real",
            "fixture_only": False,
            "actual_rollback_verified": True,
            "production_state_modified": False,
            "environment": {
                "isolated": True,
                "production_modified": False,
                "candidate_id": current_candidate.get("candidate_id"),
                "candidate_digest": current_candidate.get("candidate_digest"),
                "isolation_id": isolation_context.get("isolation_id"),
                "isolation_manifest_sha256": isolation_context.get("manifest_sha256"),
                "isolation_root_sha256": isolation.get("isolation_root_sha256"),
                "ports_disjoint_from_production": bool(
                    isolation.get("ports_disjoint_from_production")
                ),
                "paths_disjoint_from_production": bool(isolation.get("paths_isolated")),
            },
            "before_state": {
                "release_id": current_release_id,
                "git_commit": current_commit,
                "manifest_digest": current_digest,
                "source_sha256": (
                    before_state.get("source_sha256")
                    if isinstance(before_state, Mapping)
                    and isinstance(before_state.get("source_sha256"), str)
                    and SHA256_RE.fullmatch(str(before_state.get("source_sha256")))
                    else None
                ),
            },
            "switch": {
                "executed": True,
                "to_version": current_release_id,
                "exit_code": 0,
            },
            "rollback": {
                "triggered": True,
                "executed": True,
                "completed": True,
                "from_version": current_release_id,
                "to_version": previous_release_id,
                "exit_code": 0,
            },
            "after_state": {
                "release_id": previous_release_id,
                "git_commit": previous_commit,
                "manifest_digest": previous_digest,
                "artifact_verification_passed": True,
            },
            "health_checks": health_checks,
            "artifacts": {
                role: {
                    "before_sha256": artifact_checks.get(role, {}).get("before_hashes", []),
                    "after_sha256": artifact_checks.get(role, {}).get("after_hashes", []),
                    "verified": bool(artifact_checks.get(role, {}).get("verified")),
                }
                for role in REQUIRED_ARTIFACT_ROLES
            },
            "logs": {
                kind: {
                    "verified": bool(log_checks.get(kind, {}).get("verified")),
                    "sha256": log_checks.get(kind, {}).get("sha256"),
                    "size": log_checks.get(kind, {}).get("size"),
                }
                for kind in REQUIRED_LOG_KINDS
            },
            "trace_ids": trace_ids,
            "failure_handling": {
                "defined": True,
                "step_count": len(steps) if isinstance(steps, list) else 0,
            },
        }
        sanitized["verification_digest"] = _canonical_digest(sanitized)
    return checks, blockers, sanitized


def _execution_contract_document() -> dict[str, Any]:
    return {
        "schema_version": "mat-ai/stage20-wp4-execution-contract/v1",
        "description": (
            "Contract for the external isolated rollback harness. The harness "
            "must produce real files outside the production project; this audit "
            "verifies their hashes and never starts or stops production services."
        ),
        "required_top_level_fields": list(REQUIRED_EXECUTION_FIELDS)
        + [
            "schema_version",
            "status",
            "mode",
            "fixture_only",
            "actual_rollback_verified",
            "production_state_modified",
            "trace_ids",
            "failure_handling",
        ],
        "required_artifact_roles": list(REQUIRED_ARTIFACT_ROLES),
        "required_log_kinds": list(REQUIRED_LOG_KINDS),
        "required_health_phases": list(REQUIRED_HEALTH_PHASES),
        "rollback_sequence": list(REQUIRED_ROLLBACK_SEQUENCE),
        "forbidden": [
            "fixture_only=true",
            "injected_adapter_as_real_rollback",
            "mode=plan_only",
            "production_state_modified=true",
            "isolation_ports_overlap_production",
            "execution_logs_outside_isolation_root",
            "temporary_git_fixture_as_real_rollback",
        ],
        "example_shape": {
            "schema_version": VERIFICATION_SCHEMA,
            "status": "verified",
            "mode": "isolated_real",
            "fixture_only": False,
            "actual_rollback_verified": True,
            "production_state_modified": False,
            "environment": {
                "isolated": True,
                "production_modified": False,
                "isolation_id": "isolated-run-001",
                "isolation_manifest_sha256": "<isolation-manifest-sha256>",
            },
            "before_state": {
                "release_id": "<current-release-id>",
                "git_commit": "<current-commit>",
                "manifest_digest": "<current-manifest-digest>",
            },
            "switch": {
                "executed": True,
                "to_version": "<current-release-id>",
                "exit_code": 0,
            },
            "rollback": {
                "triggered": True,
                "executed": True,
                "completed": True,
                "from_version": "<current-release-id>",
                "to_version": "<previous-release-id>",
                "exit_code": 0,
            },
            "after_state": {
                "release_id": "<previous-release-id>",
                "git_commit": "<previous-commit>",
                "manifest_digest": "<previous-manifest-digest>",
                "artifact_verification_passed": True,
            },
            "health_checks": {
                "passed": True,
                "check_count": 12,
                "failed_count": 0,
                "before_rollback": {
                    "passed": True,
                    "check_count": 6,
                    "failed_count": 0,
                    "api": True,
                    "mcp": True,
                },
                "after_rollback": {
                    "passed": True,
                    "check_count": 6,
                    "failed_count": 0,
                    "api": True,
                    "mcp": True,
                },
            },
            "artifacts": {
                "code": {
                    "before": {"git_commit": "<current-commit>", "sha256": "<sha256>"},
                    "after": {"git_commit": "<previous-commit>", "sha256": "<sha256>"},
                },
                "model": {
                    "before": [{"sha256": "<current-model-sha256>"}],
                    "after": [{"sha256": "<previous-model-sha256>"}],
                },
                "config": {
                    "before": {"sha256": "<current-config-sha256>"},
                    "after": {"sha256": "<previous-config-sha256>"},
                },
                "data": {
                    "before": {"sha256": "<current-data-manifest-sha256>"},
                    "after": {"sha256": "<previous-data-manifest-sha256>"},
                },
            },
            "logs": {
                kind: {"path": f"logs/{kind}.log", "sha256": "<sha256>"}
                for kind in REQUIRED_LOG_KINDS
            },
            "trace_ids": ["<trace-id>"],
            "failure_handling": {
                "defined": True,
                "steps": [
                    "停止隔离实例",
                    "保留失败日志和版本指纹",
                    "恢复隔离快照并重新执行健康检查",
                ],
            },
        },
    }


def _blocker_messages(codes: Sequence[str]) -> list[str]:
    return [FAILURE_TEXT.get(code, code) for code in codes]


def _recovery_failure_policy() -> list[str]:
    return [
        "停止隔离环境中的回滚动作，保持生产服务与生产数据不变。",
        "保存失败阶段日志、当前进程状态、版本摘要和 Trace，不删除原始证据。",
        "从隔离快照重新创建干净实例，确认端口、运行目录和数据目录仍与生产隔离。",
        "重新校验 V2 与 V1 的代码、模型、配置和数据摘要后再执行回滚。",
        "若隔离环境仍无法恢复，保持 WP4 阻断，禁止把失败演练改写为通过。",
    ]


def _render_readiness_markdown(report: Mapping[str, Any]) -> str:
    status = report.get("status")
    isolated = (report.get("environment") or {}).get("isolated")
    blockers = list(report.get("blocking_findings") or [])
    reasons = list(report.get("failure_reasons") or [])
    readiness = report.get("readiness") or {}
    local_stack = report.get("local_stack_isolation") or {}
    candidate = report.get("current_candidate") or {}
    current_manifest = report.get("current_release_manifest") or {}
    previous = report.get("previous_stable_release") or {}
    isolation = report.get("isolation") or {}
    execution = report.get("execution_report") or {}

    lines = [
        "# Stage 20 WP4：隔离环境真实回滚审计",
        "",
        f"- 状态：`{status}`。",
        f"- 审计完成：`{str(report.get('ok')).lower()}`。",
        f"- 实际回滚已验证：`{str(report.get('actual_rollback_verified')).lower()}`。",
        f"- WP4 完成：`{str(report.get('wp4_completed')).lower()}`。",
        f"- 生产状态已修改：`{str(report.get('production_state_modified')).lower()}`。",
        f"- 隔离环境就绪：`{str(bool(isolated)).lower()}`。",
        f"- 审计时间：`{report.get('audited_at')}`。",
        "",
        "## 版本与指纹",
        "",
        f"- 当前候选：`{candidate.get('candidate_id') or '未提供'}`；"
        f"候选摘要：`{candidate.get('candidate_digest') or '未提供'}`。",
        f"- 当前 Git Commit：`{candidate.get('git_commit') or '未提供'}`；"
        f"工作树干净：`{str(bool(candidate.get('working_tree_clean'))).lower()}`。",
        f"- 当前正式 Release Manifest：`{current_manifest.get('path') or '未提供'}`；"
        f"有效：`{str(bool(current_manifest.get('valid'))).lower()}`。",
        f"- 上一稳定版本：`{previous.get('path') or '未提供'}`；"
        f"有效：`{str(bool(previous.get('valid'))).lower()}`。",
        f"- 隔离环境清单：`{isolation.get('path') or '未提供'}`；"
        f"就绪：`{str(bool(isolation.get('ready'))).lower()}`。",
        f"- 真实回滚执行报告：`{execution.get('path') or '未提供'}`；"
        f"验证通过：`{str(bool(execution.get('verified'))).lower()}`。",
        "",
        "## 执行前检查",
        "",
        "| 检查项 | 结果 |",
        "| --- | --- |",
        f"| 当前候选快照指纹可用 | `{str(bool(readiness.get('current_candidate_fingerprint_available'))).lower()}` |",
        f"| 当前正式版本资产指纹可用 | `{str(bool(readiness.get('current_asset_fingerprint_ready'))).lower()}` |",
        f"| 上一稳定版本存在且可核验 | `{str(bool(readiness.get('previous_stable_release_ready'))).lower()}` |",
        f"| 两版本模型资产可核验 | `{str(bool(readiness.get('both_model_assets_accessible'))).lower()}` |",
        f"| 两版本配置可恢复 | `{str(bool(readiness.get('both_configs_recoverable'))).lower()}` |",
        f"| 测试环境与生产隔离 | `{str(bool(readiness.get('isolated_environment_ready'))).lower()}` |",
        f"| 测试数据不会覆盖生产数据 | `{str(bool(readiness.get('test_data_isolated'))).lower()}` |",
        f"| 恢复失败处理方案已定义 | `{str(bool(readiness.get('recovery_failure_plan_defined'))).lower()}` |",
        f"| 全部前置条件满足 | `{str(bool(readiness.get('prerequisites_met'))).lower()}` |",
        "",
        "## 当前部署边界",
        "",
        f"- `scripts/local_stack.sh` 支持内置隔离：`{str(bool(local_stack.get('supports_builtin_isolation'))).lower()}`。",
        f"- 固定运行路径：`{', '.join(local_stack.get('fixed_runtime_paths') or []) or '无'}`。",
        f"- 固定服务端口：`{', '.join(str(item) for item in (local_stack.get('fixed_ports') or [])) or '无'}`。",
        "- 独立回滚演练必须使用独立目录、独立端口和隔离数据目录；不得停止或改写当前生产服务来模拟测试。",
        "- Stage 19 的临时 Git 夹具只证明回滚计划的逻辑，不算真实版本回滚。",
        "",
    ]
    if report.get("actual_rollback_verified"):
        lines.extend([
            "## 真实回滚结论",
            "",
            f"- 验证报告：`{report.get('verification_report') or VERIFICATION_NAME}`。",
            f"- 验证摘要：`{report.get('verification_digest') or '已生成'}`。",
            "- V2 部署、回滚前健康检查、V2→V1 触发、回滚后健康检查和两版资产校验均已形成证据。",
            "",
        ])
    else:
        lines.extend([
            "## 结论",
            "",
            "当前缺少安全隔离的真实回滚条件，WP4 保持阻断。本审计只读取版本、配置和证据文件，"
            "没有启动、停止或修改生产服务，也没有修改模型、数据或 MatCurvs 数据划分。",
            "",
        ])
    lines.extend(["## 阻断项", ""])
    if blockers:
        for code, reason in zip(blockers, reasons):
            lines.append(f"- `{code}`：{reason}")
    else:
        lines.append("- 无。")
    lines.extend([
        "",
        "## 要求的回滚顺序",
        "",
        "```text",
        "Version V2",
        "    |",
        "Health Check",
        "    |",
        "Rollback Trigger",
        "    |",
        "Version V1",
        "    |",
        "Health Check",
        "    |",
        "Artifact Verification",
        "```",
        "",
        "## 恢复失败处理",
        "",
    ])
    lines.extend(
        f"{index}. {step}"
        for index, step in enumerate(report.get("recovery_failure_policy") or [], 1)
    )
    lines.extend(["", "## 关闭条件", ""])
    lines.extend(f"- {item}" for item in report.get("next_actions") or [])
    lines.extend(["", "## 交付物", ""])
    for label, path in (report.get("outputs") or {}).items():
        lines.append(f"- `{label}`：`{path}`")
    lines.append("")
    return "\n".join(lines)


def validate_stage20_wp4_audit_report(
    report: Mapping[str, Any],
    *,
    root: str | Path | None = None,
) -> dict[str, Any]:
    """Validate a WP4 readiness audit, including the WP3 report contract."""
    errors: list[str] = []
    if not isinstance(report, Mapping):
        return {
            "schema_version": CHECK_SCHEMA,
            "ok": False,
            "errors": ["report must be an object"],
        }
    if report.get("schema_version") != AUDIT_SCHEMA:
        errors.append(f"schema_version must equal {AUDIT_SCHEMA}")
    if report.get("release_ready") is not False:
        errors.append("release_ready must remain false")
    if report.get("fixture_only") is not False:
        errors.append("fixture_only must be false")
    if report.get("production_state_modified") is not False:
        errors.append("production_state_modified must be false")
    status = report.get("status")
    if status == "verified":
        if report.get("actual_rollback_verified") is not True:
            errors.append("verified report requires actual_rollback_verified=true")
        if report.get("wp4_completed") is not True:
            errors.append("verified report requires wp4_completed=true")
        if report.get("blocking_findings"):
            errors.append("verified report must not contain blocking findings")
        environment = report.get("environment")
        if not (
            isinstance(environment, Mapping)
            and environment.get("isolated") is True
            and environment.get("production_modified") is not True
        ):
            errors.append("verified report requires an isolated environment")
        for name in REQUIRED_EXECUTION_FIELDS:
            if not report.get(name):
                errors.append(f"verified report requires non-empty {name}")
        artifacts = report.get("artifacts")
        if not isinstance(artifacts, Mapping):
            errors.append("verified report requires artifacts")
        else:
            for role in REQUIRED_ARTIFACT_ROLES:
                if not artifacts.get(role):
                    errors.append(f"verified report requires artifact role: {role}")
        health = report.get("health_checks")
        if not isinstance(health, Mapping) or not (
            health.get("passed") is True or _health_phase_ok(health)
        ):
            errors.append("verified report requires passing health_checks")
        if not (report.get("trace_ids") or report.get("trace_id")):
            errors.append("verified report requires trace_ids")
    elif status == "wp4_real_rollback_blocked":
        if report.get("actual_rollback_verified") is not False:
            errors.append("blocked report requires actual_rollback_verified=false")
        if report.get("wp4_completed") is not False:
            errors.append("blocked report requires wp4_completed=false")
        if not report.get("blocking_findings"):
            errors.append("blocked report must list blocking findings")
    else:
        errors.append("status must be verified or wp4_real_rollback_blocked")

    outputs = report.get("outputs")
    if not isinstance(outputs, Mapping) or not outputs:
        errors.append("outputs must be a non-empty object")
    else:
        for path in outputs.values():
            if not isinstance(path, str) or path.startswith("/") or ".." in Path(path).parts:
                errors.append("outputs must be project-relative paths")

    if root is not None:
        root_text = str(Path(root).expanduser().resolve())
        serialized = json.dumps(report, ensure_ascii=False, sort_keys=True)
        if root_text in serialized:
            errors.append("report contains an absolute project path")
    return {
        "schema_version": CHECK_SCHEMA,
        "ok": not errors,
        "errors": list(dict.fromkeys(errors)),
        "status": status,
        "actual_rollback_verified": report.get("actual_rollback_verified"),
        "blocking_finding_count": len(report.get("blocking_findings") or []),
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
        raise Stage20WP4RollbackError("output_outside_project_root") from exc


def run_stage20_wp4_audit(
    project_root: str | Path,
    *,
    output_dir: str | Path | None = None,
    overwrite: bool = False,
    current_release_manifest: str | Path | None = None,
    previous_stable_manifest: str | Path | None = None,
    isolation_manifest: str | Path | None = None,
    execution_report: str | Path | None = None,
) -> dict[str, Any]:
    """Audit WP4 readiness and emit a verified report only when evidence passes."""
    root = Path(project_root).expanduser().resolve()
    if not root.is_dir():
        raise Stage20WP4RollbackError("project_root_missing")
    destination = (
        Path(output_dir).expanduser().resolve()
        if output_dir is not None
        else root / DEFAULT_OUTPUT_DIR_REL
    )
    try:
        destination.relative_to(root)
    except ValueError as exc:
        raise Stage20WP4RollbackError("output_outside_project_root") from exc

    output_paths = {
        "readiness": destination / READINESS_MD_NAME,
        "audit": destination / AUDIT_NAME,
        "execution_contract": destination / CONTRACT_NAME,
    }
    existing = [path for path in output_paths.values() if path.exists()]
    if existing and not overwrite:
        raise Stage20WP4RollbackError(
            f"stage20_wp4_output_exists:{existing[0].name}"
        )

    git = _git_state(root)
    registry = _mcp_registry(root)
    local_stack = _inspect_local_stack(root)
    candidate, candidate_blockers = _inspect_candidate_inventory(root)
    blockers: list[str] = list(candidate_blockers)

    if candidate.get("git_commit") and git.get("head") != candidate.get("git_commit"):
        blockers.append("candidate_git_commit_mismatch")
    if not git.get("working_tree_clean") or candidate.get("working_tree_clean") is False:
        blockers.append("candidate_workspace_dirty")

    current_value = current_release_manifest or FORMAL_RELEASE_MANIFEST_REL
    current_uses_formal_path = (
        current_release_manifest is None
        or _safe_project_relative(root, current_release_manifest)
        == FORMAL_RELEASE_MANIFEST_REL.as_posix()
    )
    if not current_uses_formal_path:
        blockers.append("formal_release_manifest_required")
    current_info, current_blockers, current_payload = _load_release_manifest(
        root,
        current_value,
        label=(
            "formal_release_manifest"
            if current_uses_formal_path
            else "current_release_manifest"
        ),
        require_rollback=True,
    )
    blockers.extend(current_blockers)

    previous_value: str | Path | None = previous_stable_manifest
    rollback_target_rel: str | None = None
    if isinstance(current_payload, Mapping):
        rollback = current_payload.get("rollback")
        if isinstance(rollback, Mapping):
            target = rollback.get("target_manifest")
            if isinstance(target, str):
                rollback_target_rel = _safe_project_relative(root, target)
    if previous_value is None:
        if rollback_target_rel:
            previous_value = rollback_target_rel
        else:
            previous_value = _stage19_previous_manifest_value(root)
    previous_info, previous_blockers, previous_payload = _load_release_manifest(
        root,
        previous_value,
        label="previous_stable_release",
        require_rollback=False,
    )
    blockers.extend(previous_blockers)
    if (
        rollback_target_rel
        and previous_info.get("path")
        and rollback_target_rel != previous_info.get("path")
    ):
        blockers.append("rollback_target_manifest_mismatch")

    current_fp = current_info.get("fingerprints")
    previous_fp = previous_info.get("fingerprints")
    if isinstance(current_fp, Mapping) and isinstance(previous_fp, Mapping):
        if (
            current_fp.get("release_id") == previous_fp.get("release_id")
            or current_fp.get("git_commit") == previous_fp.get("git_commit")
            or current_fp.get("manifest_digest") == previous_fp.get("manifest_digest")
        ):
            blockers.append("current_previous_release_not_distinct")
        if not _is_ancestor(
            root,
            str(previous_fp.get("git_commit") or ""),
            str(current_fp.get("git_commit") or ""),
        ):
            blockers.append("previous_release_not_ancestor_of_current")

    isolation_info, isolation_blockers, isolation_context = _validate_isolation_manifest(
        root,
        isolation_manifest,
        registry=registry,
    )
    blockers.extend(isolation_blockers)

    execution_info, execution_blockers, verification = _validate_execution_report(
        root,
        execution_report,
        current_candidate=candidate,
        isolation=isolation_info,
        isolation_context=isolation_context,
        current_manifest=current_info,
        current_payload=current_payload,
        previous_manifest=previous_info,
        previous_payload=previous_payload,
    )
    blockers.extend(execution_blockers)
    blockers = list(dict.fromkeys(blockers))

    verified = bool(
        not blockers
        and verification is not None
        and execution_info.get("verified") is True
        and current_info.get("valid") is True
        and previous_info.get("valid") is True
        and isolation_info.get("ready") is True
    )
    verification_path = destination / VERIFICATION_NAME
    if verified and verification_path.exists() and not overwrite:
        raise Stage20WP4RollbackError(
            f"stage20_wp4_output_exists:{verification_path.name}"
        )
    outputs = {
        label: _output_label(root, path)
        for label, path in output_paths.items()
    }
    if verified:
        outputs["verification_report"] = _output_label(root, verification_path)

    current_candidate_fingerprint_available = bool(
        candidate.get("candidate_digest_matches")
        and candidate.get("source_snapshot_sha256")
    )
    current_asset_fingerprint_ready = bool(
        current_candidate_fingerprint_available
        and current_info.get("valid") is True
        and candidate.get("working_tree_clean") is True
        and git.get("working_tree_clean") is True
        and candidate.get("git_commit") == git.get("head")
    )
    previous_stable_ready = bool(previous_info.get("valid"))
    artifact_checks = execution_info.get("artifacts") or {}
    both_model_assets = bool(
        verified
        and artifact_checks.get("model", {}).get("verified")
    )
    both_configs = bool(
        verified
        and artifact_checks.get("config", {}).get("verified")
    )
    isolated_ready = bool(isolation_info.get("ready"))
    test_data_isolated = bool(
        isolated_ready
        and isolation_info.get("paths_isolated") is True
        and isolation_info.get("production_write_disabled") is True
    )
    recovery_failure_plan_defined = True
    readiness = {
        "current_candidate_fingerprint_available": current_candidate_fingerprint_available,
        "current_asset_fingerprint_ready": current_asset_fingerprint_ready,
        "previous_stable_release_ready": previous_stable_ready,
        "both_model_assets_accessible": both_model_assets,
        "both_configs_recoverable": both_configs,
        "isolated_environment_ready": isolated_ready,
        "test_data_isolated": test_data_isolated,
        "recovery_failure_plan_defined": recovery_failure_plan_defined,
        "prerequisites_met": bool(
            verified
            and current_asset_fingerprint_ready
            and previous_stable_ready
            and both_model_assets
            and both_configs
            and isolated_ready
            and test_data_isolated
            and recovery_failure_plan_defined
        ),
    }

    audit_report: dict[str, Any] = {
        "schema_version": AUDIT_SCHEMA,
        "status": "verified" if verified else "wp4_real_rollback_blocked",
        "ok": True,
        "wp4_completed": verified,
        "actual_rollback_verified": verified,
        "fixture_only": False,
        "mode": "isolated_real" if verified else "blocked",
        "release_ready": False,
        "production_state_modified": False,
        "generated_at": _utc_now(),
        "audited_at": _utc_now(),
        "current_git_state": git,
        "current_candidate": candidate,
        "current_release_manifest": current_info,
        "previous_stable_release": previous_info,
        "local_stack_isolation": local_stack,
        "isolation": isolation_info,
        "execution_report": execution_info,
        "readiness": readiness,
        "recovery_failure_policy": _recovery_failure_policy(),
        "required_rollback_sequence": list(REQUIRED_ROLLBACK_SEQUENCE),
        "blocking_findings": blockers,
        "failure_reasons": _blocker_messages(blockers),
        "next_actions": [
            "提交并冻结当前版本，形成正式 Release Manifest。",
            "确定上一稳定版本，验证其 Git Commit、模型、配置和数据 Manifest。",
            "准备与生产目录、端口、数据目录完全隔离的测试环境清单。",
            "在隔离环境执行 V2→V1 回滚，保存部署、切换、回滚、健康检查和产物校验日志。",
            "使用本脚本校验回滚证据；证据不完整时继续保持 release_ready=false。",
        ],
        "outputs": outputs,
    }
    if verified and verification is not None:
        audit_report.update({
            "environment": verification["environment"],
            "before_state": verification["before_state"],
            "switch": verification["switch"],
            "rollback": verification["rollback"],
            "after_state": verification["after_state"],
            "health_checks": verification["health_checks"],
            "artifacts": verification["artifacts"],
            "logs": verification["logs"],
            "trace_ids": verification["trace_ids"],
            "verification_report": outputs["verification_report"],
            "verification_digest": verification.get("verification_digest"),
        })

    validation = validate_stage20_wp4_audit_report(audit_report, root=root)
    if not validation.get("ok"):
        raise Stage20WP4RollbackError(
            "stage20_wp4_report_invalid:" + "; ".join(validation.get("errors") or [])
        )

    _write_text(output_paths["readiness"], _render_readiness_markdown(audit_report))
    _write_text(output_paths["audit"], _serialize_json(audit_report))
    _write_text(output_paths["execution_contract"], _serialize_json(_execution_contract_document()))
    if verified and verification is not None:
        _write_text(verification_path, _serialize_json(verification))
    return audit_report
