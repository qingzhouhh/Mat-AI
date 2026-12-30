"""Stage 20 WP4.2 isolated V2 -> V1 rollback execution.

The executor refuses to run unless both formal releases, a clean candidate,
and a disjoint isolation manifest are present. It materializes committed
source trees into the isolation root instead of switching the production
checkout, starts an isolated deterministic API/MCP profile, and emits raw
execution evidence for WP4.3 validation.
"""
from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time
import uuid
from typing import Any, Protocol

import httpx2
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from matcurvs_patch.runtime.stage20_wp4_isolation import (
    verify_manifest_assets,
    verify_workspace_commit,
)
from matcurvs_patch.runtime.stage20_wp4_rollback import (
    VERIFICATION_SCHEMA,
    _inspect_candidate_inventory,
    _load_release_manifest,
    _mcp_registry,
    _path_is_within,
    _sha256_file,
    _validate_isolation_manifest,
    _git_state,
)


EXECUTION_REPORT_NAME = "wp4_execution_evidence.json"
DEFAULT_EXECUTION_REPORT_REL = Path(
    "docs/release/stage20/wp4_rollback/wp4_execution_evidence.json"
)
FORMAL_RELEASE_MANIFEST = Path("data/release_manifest.json")
RUNTIME_EXECUTION_SCHEMA = "mat-ai/stage20-wp4-execution-result/v1"
ROLLBACK_SEQUENCE = (
    "Version V2",
    "Health Check",
    "Rollback Trigger",
    "Version V1",
    "Health Check",
    "Artifact Verification",
)
MINIMAL_SERVICE_PROFILE = "isolated_deterministic_api_mcp"


class Stage20WP4ExecutionError(RuntimeError):
    """Raised when the isolated rollback cannot be executed safely."""


class IsolatedRollbackAdapter(Protocol):
    """Minimal runtime adapter used by the rollback orchestrator."""

    def start_release(self, release_key: str, workspace: Path) -> dict[str, Any]:
        ...

    def stop_release(self, release_key: str, workspace: Path) -> dict[str, Any]:
        ...

    def health_check(
        self,
        release_key: str,
        workspace: Path,
    ) -> dict[str, Any]:
        ...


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


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _write_log(path: Path, payload: Mapping[str, Any]) -> dict[str, str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    path.write_text(text, encoding="utf-8")
    return {
        "path": path.as_posix(),
        "sha256": _sha256_file(path),
    }


def _safe_message(value: Any, roots: Sequence[Path]) -> str:
    text = f"{type(value).__name__}: {value}" if isinstance(value, BaseException) else str(value)
    for index, root in enumerate(roots):
        raw = str(root.resolve())
        text = text.replace(raw, f"<root-{index}>")
    return text[:500]


def _extract_git_commit_to_workspace(
    project_root: Path,
    commit: str,
    destination: Path,
) -> None:
    destination.mkdir(parents=True, exist_ok=False)
    process = subprocess.Popen(
        ["git", "archive", "--format=tar", commit],
        cwd=project_root,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert process.stdout is not None
    try:
        with tarfile.open(fileobj=process.stdout, mode="r|*") as archive:
            for member in archive:
                if member.issym() or member.islnk():
                    raise Stage20WP4ExecutionError("git_archive_link_not_allowed")
                target = (destination / member.name).resolve()
                if not _path_is_within(target, destination):
                    raise Stage20WP4ExecutionError("git_archive_path_escape")
                archive.extract(
                    member,
                    destination,
                    set_attrs=False,
                    filter="data",
                )
    finally:
        stdout_close = process.stdout.close()
        stderr = process.stderr.read() if process.stderr is not None else b""
        return_code = process.wait(timeout=120)
        del stdout_close
    if return_code != 0:
        detail = stderr.decode("utf-8", errors="replace")[:300]
        raise Stage20WP4ExecutionError(f"git_archive_failed:{detail}")


def _stage_asset_from_project(
    project_root: Path,
    workspace: Path,
    entry: Mapping[str, Any],
    *,
    symlink: bool,
) -> dict[str, Any]:
    relative = str(entry.get("path") or "").strip()
    expected = str(entry.get("sha256") or "").lower()
    relative_path = Path(relative)
    if (
        not relative
        or relative_path.is_absolute()
        or any(part in {"", ".", ".."} for part in relative_path.parts)
        or len(expected) != 64
    ):
        return {"path": relative, "action": "invalid_manifest", "verified": False}
    workspace_root = workspace.resolve()
    target = workspace_root / relative_path
    cursor = workspace_root
    for part in relative_path.parent.parts:
        cursor = cursor / part
        if cursor.is_symlink():
            return {"path": relative, "action": "workspace_parent_symlink", "verified": False}
    if not _path_is_within(target.parent.resolve(), workspace_root):
        return {"path": relative, "action": "path_escape", "verified": False}
    if target.is_symlink() or target.is_file():
        if not target.is_file():
            return {"path": relative, "action": "target_invalid", "verified": False}
        verified = _sha256_file(target) == expected
        return {
            "path": relative,
            "action": "already_present_symlink" if target.is_symlink() else "already_present",
            "verified": verified,
        }
    source_lexical = project_root / relative_path
    source = source_lexical.resolve()
    if not _path_is_within(source, project_root) or not source.is_file():
        return {"path": relative, "action": "source_missing", "verified": False}
    if _sha256_file(source) != expected:
        return {"path": relative, "action": "source_hash_mismatch", "verified": False}
    target.parent.mkdir(parents=True, exist_ok=True)
    if not _path_is_within(target.parent.resolve(), workspace_root):
        return {"path": relative, "action": "path_escape", "verified": False}
    if symlink:
        target.symlink_to(source, target_is_directory=False)
        action = "readonly_symlink"
    else:
        shutil.copy2(source, target)
        action = "isolated_copy"
    return {
        "path": relative,
        "action": action,
        "verified": _sha256_file(target) == expected,
    }


def materialize_release_workspace(
    project_root: str | Path,
    isolation_root: str | Path,
    manifest: Mapping[str, Any],
    *,
    release_key: str,
    run_id: str,
) -> dict[str, Any]:
    """Materialize one committed release and its bound assets in isolation."""
    root = Path(project_root).expanduser().resolve()
    isolated = Path(isolation_root).expanduser().resolve()
    if _path_is_within(isolated, root) or _path_is_within(root, isolated):
        raise Stage20WP4ExecutionError("isolation_root_not_disjoint")
    commit = str(manifest.get("git_commit") or "")
    if not commit:
        raise Stage20WP4ExecutionError("release_commit_missing")
    workspace = isolated / "releases" / run_id / release_key
    if workspace.exists():
        raise Stage20WP4ExecutionError("isolated_release_workspace_exists")
    _extract_git_commit_to_workspace(root, commit, workspace)

    commit_check = verify_workspace_commit(root, workspace, commit)
    if not commit_check.get("verified"):
        raise Stage20WP4ExecutionError("isolated_workspace_commit_mismatch")

    staged: list[dict[str, Any]] = []
    config = manifest.get("configuration")
    if isinstance(config, Mapping):
        staged.append(_stage_asset_from_project(root, workspace, config, symlink=False))
    for entry in manifest.get("models") or []:
        if isinstance(entry, Mapping):
            staged.append(_stage_asset_from_project(root, workspace, entry, symlink=True))
    for entry in manifest.get("data_manifests") or []:
        if isinstance(entry, Mapping):
            staged.append(_stage_asset_from_project(root, workspace, entry, symlink=False))
    if not staged or not all(item.get("verified") for item in staged):
        failed = [item for item in staged if not item.get("verified")]
        raise Stage20WP4ExecutionError(
            "isolated_release_asset_staging_failed:" + json.dumps(failed, ensure_ascii=False)
        )

    asset_check = verify_manifest_assets(
        workspace,
        manifest,
        trusted_source_root=root,
    )
    if not asset_check.get("verified"):
        raise Stage20WP4ExecutionError("isolated_manifest_assets_not_verified")

    required_dirs = (
        "data/jobs",
        "data/eln",
        "data/reviews",
        "data/uploads",
        "data/outputs",
        "data/artifacts",
        "data/runtime/pids",
        "data/runtime/job-results",
        "data/logs/jobs",
        "data/cache/paddlex",
        "data/matcurvs_outputs",
        "data/literature",
        "data/datasets",
    )
    for relative in required_dirs:
        (workspace / relative).mkdir(parents=True, exist_ok=True)
    return {
        "release_key": release_key,
        "workspace_sha256": _sha256_bytes(str(workspace).encode("utf-8")),
        "commit_check": commit_check,
        "asset_check": asset_check,
        "staged_asset_count": len(staged),
        "staged_assets_verified": True,
    }


def _artifact_snapshot(
    manifest: Mapping[str, Any],
    *,
    code_sha256: str,
) -> dict[str, Any]:
    models = manifest.get("models") if isinstance(manifest.get("models"), list) else []
    data = (
        manifest.get("data_manifests")
        if isinstance(manifest.get("data_manifests"), list)
        else []
    )
    config = manifest.get("configuration") if isinstance(manifest.get("configuration"), Mapping) else {}
    return {
        "code": {
            "git_commit": manifest.get("git_commit"),
            "sha256": code_sha256,
        },
        "model": [
            {"path": item.get("path"), "sha256": item.get("sha256")}
            for item in models
            if isinstance(item, Mapping)
        ],
        "config": {
            "path": config.get("path"),
            "sha256": config.get("sha256"),
        },
        "data": [
            {"path": item.get("path"), "sha256": item.get("sha256")}
            for item in data
            if isinstance(item, Mapping)
        ],
    }


def _code_snapshot_sha256(project_root: Path, commit: str) -> str:
    completed = subprocess.run(
        ["git", "ls-tree", "-r", "--full-tree", commit],
        cwd=project_root,
        capture_output=True,
        timeout=60,
        check=False,
    )
    if completed.returncode != 0:
        raise Stage20WP4ExecutionError("git_ls_tree_failed")
    return _sha256_bytes(completed.stdout)


def _service_port_environment(ports: Mapping[str, int]) -> dict[str, str]:
    mapping = {
        "materials-literature": ("LITERATURE", ports.get("materials-literature")),
        "materials-property": ("PROPERTY", ports.get("materials-property")),
        "materials-structure": ("STRUCTURE", ports.get("materials-structure")),
        "materials-calc": ("MATERIALS_CALC", ports.get("materials-calc")),
        "matcurvs": ("MATCURVS", ports.get("matcurvs")),
        "materials-document": ("DOCUMENT", ports.get("materials-document")),
        "materials-eln": ("ELN", ports.get("materials-eln")),
    }
    env: dict[str, str] = {}
    public_map: dict[str, int] = {}
    for name, (short, port) in mapping.items():
        if type(port) is int:
            env[f"MATERIAL_AGENT_MCP_{short}_PORT"] = str(port)
            public_map[name] = port
    env["MATERIAL_AGENT_MCP_PORTS_JSON"] = json.dumps(public_map, sort_keys=True)
    return env


def _port_in_use(port: int) -> bool:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.4)
        return sock.connect_ex(("127.0.0.1", port)) == 0


async def _mcp_check(port: int, timeout: float = 5.0) -> dict[str, Any]:
    async def operation() -> int:
        async with httpx2.AsyncClient(timeout=timeout) as client:
            async with streamable_http_client(
                f"http://127.0.0.1:{port}/mcp",
                http_client=client,
            ) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    tools = await session.list_tools()
                    return len(tools.tools)

    try:
        tool_count = await asyncio.wait_for(operation(), timeout=timeout)
        return {"ready": True, "port": port, "tool_count": tool_count}
    except BaseException as exc:
        return {
            "ready": False,
            "port": port,
            "tool_count": 0,
            "error": _safe_message(exc, []),
        }


class LocalStackIsolationAdapter:
    """Start, stop and probe the real stack inside an isolated release tree."""

    def __init__(
        self,
        project_root: Path,
        isolation_root: Path,
        isolation_manifest: Mapping[str, Any],
    ) -> None:
        self.project_root = project_root.resolve()
        self.isolation_root = isolation_root.resolve()
        self.isolation_manifest = dict(isolation_manifest)
        self.ports = {
            str(key): int(value)
            for key, value in isolation_manifest.get("ports", {}).items()
            if type(value) is int
        }
        self.registry = _mcp_registry(self.project_root)

    def _environment(self, release_key: str, workspace: Path) -> dict[str, str]:
        env = os.environ.copy()
        runtime = self.isolation_root / "runtime" / release_key
        logs = self.isolation_root / "logs" / "services" / release_key
        pids = self.isolation_root / "pids" / release_key
        sockets = self.isolation_root / "sockets" / release_key
        cache = runtime / "matcurvs_cache"
        outputs = runtime / "matcurvs_outputs"
        runtime_cache = runtime / "cache"
        runtime_env = runtime / "environment"
        for path in (
            runtime,
            logs,
            pids,
            sockets,
            cache,
            outputs,
            runtime_cache,
            runtime_env,
        ):
            path.mkdir(parents=True, exist_ok=True)
        env_file = self.isolation_root / "config" / "security.env"
        env_file.parent.mkdir(parents=True, exist_ok=True)
        if not env_file.exists():
            env_file.write_text("", encoding="utf-8")
        job_db = workspace / "data" / "jobs" / "agent_jobs.db"
        review_db = workspace / "data" / "reviews" / "materials_review.db"
        eln_db = workspace / "data" / "eln" / "materials_agent.db"

        env.update(_service_port_environment(self.ports))
        env.update(
            {
                "MATERIAL_AGENT_STACK_ROOT": str(workspace),
                "MATERIAL_AGENT_PYTHON": str(Path(sys.executable).resolve()),
                "MATERIAL_AGENT_RUNTIME_DIR": str(runtime),
                "MATERIAL_AGENT_PID_DIR": str(pids),
                "MATERIAL_AGENT_LOG_DIR": str(logs),
                "MATERIAL_AGENT_SOCKET_DIR": str(sockets),
                "MATERIAL_AGENT_ENV_FILE": str(env_file),
                "MATERIAL_AGENT_AGENT_PORT": str(self.ports["agent_api"]),
                "MATERIAL_AGENT_PUBLIC_API_PORT": str(
                    self.ports.get("public_api", self.ports["agent_api"])
                ),
                "MATERIAL_AGENT_ALLOW_DEGRADED": "1",
                "MATERIAL_AGENT_DISABLE_TUNNEL": "1",
                "MATERIAL_AGENT_SKIP_CHAT_MODEL": "1",
                "MATERIAL_AGENT_SKIP_AUX_SERVICES": "1",
                "MATERIAL_AGENT_REQUIRE_CHAT_MODEL": "0",
                "MATERIAL_AGENT_OCR_SOCKET": str(sockets / "ocr-paddle.sock"),
                "MATERIAL_AGENT_PLOTTRACER_SOCKET": str(sockets / "plottracer.sock"),
                "MATERIAL_AGENT_PADDLE_CACHE_HOME": str(runtime / "paddlex"),
                "MATERIAL_AGENT_GPU_INTEGRITY_FILE": str(runtime / "gpu_integrity.json"),
                "MATERIAL_AGENT_JOB_DB": str(job_db),
                "MATERIAL_AGENT_TRACE_DB": str(job_db),
                "MATERIAL_AGENT_REVIEW_DB": str(review_db),
                "MATERIAL_AGENT_ELN_DB": str(eln_db),
                "MATCURVS_CACHE_ROOT": str(cache),
                "MATCURVS_OUTPUT_ROOT": str(outputs),
                # Keep interpreter and library side-writes inside the isolated
                # runtime.  These variables never repoint model/checkpoint
                # inputs; they only redirect derived caches and bytecode.
                "PYTHONPYCACHEPREFIX": str(runtime / "pycache"),
                "XDG_CACHE_HOME": str(runtime_cache / "xdg"),
                "HF_HOME": str(runtime_cache / "huggingface"),
                "TORCH_HOME": str(runtime_cache / "torch"),
                "MPLCONFIGDIR": str(runtime_cache / "matplotlib"),
                "MAT_AI_BASE_URL": (
                    f"http://127.0.0.1:{self.ports.get('llama_server', self.ports['agent_api'])}"
                ),
            }
        )
        return env

    def _run(
        self,
        workspace: Path,
        action: str,
        env: Mapping[str, str],
    ) -> dict[str, Any]:
        script = workspace / "scripts" / "local_stack.sh"
        if not script.is_file():
            return {"exit_code": -1, "output": "isolated_local_stack_missing"}
        try:
            completed = subprocess.run(
                [str(script), action, "local"] if action == "start" else [str(script), action],
                cwd=workspace,
                env=dict(env),
                capture_output=True,
                text=True,
                timeout=180,
                check=False,
            )
            output = (completed.stdout + completed.stderr)[-4000:]
            return {"exit_code": int(completed.returncode), "output": output}
        except (OSError, subprocess.SubprocessError) as exc:
            return {"exit_code": -1, "output": _safe_message(exc, [self.project_root])}

    def start_release(self, release_key: str, workspace: Path) -> dict[str, Any]:
        return self._run(workspace, "start", self._environment(release_key, workspace))

    def stop_release(self, release_key: str, workspace: Path) -> dict[str, Any]:
        result = self._run(workspace, "stop", self._environment(release_key, workspace))
        remaining: list[str] = []
        for _ in range(40):
            remaining = [
                name
                for name, port in sorted(self.ports.items())
                if _port_in_use(port)
            ]
            if not remaining:
                break
            time.sleep(0.25)
        payload = dict(result)
        payload["ports_released"] = not remaining
        payload["ports_still_in_use"] = remaining
        if remaining and payload.get("exit_code") == 0:
            payload["exit_code"] = 1
            payload["output"] = (
                str(payload.get("output") or "")
                + "\nisolated ports still in use: "
                + ", ".join(remaining)
            )[-4000:]
        return payload

    def _expected_runtime_fingerprints(self, workspace: Path) -> dict[str, str] | None:
        code = (
            "import json;"
            "from agent.runtime_contract import build_runtime_fingerprints;"
            "print(json.dumps(build_runtime_fingerprints()))"
        )
        try:
            completed = subprocess.run(
                [sys.executable, "-c", code],
                cwd=workspace,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        if completed.returncode != 0:
            return None
        try:
            payload = json.loads(completed.stdout)
        except json.JSONDecodeError:
            return None
        return payload if isinstance(payload, dict) else None

    def health_check(self, release_key: str, workspace: Path) -> dict[str, Any]:
        api_port = self.ports["agent_api"]
        checks: list[dict[str, Any]] = []
        try:
            with httpx2.Client(timeout=5.0) as client:
                health = client.get(f"http://127.0.0.1:{api_port}/health")
                checks.append(
                    {
                        "name": "agent-api-health",
                        "passed": health.status_code == 200
                        and isinstance(health.json(), dict)
                        and health.json().get("status") == "ok",
                    }
                )
                version = client.get(f"http://127.0.0.1:{api_port}/version")
                version_payload = version.json() if version.status_code == 200 else {}
                actual = version_payload.get("runtime_contract") or {}
                expected = self._expected_runtime_fingerprints(workspace) or {}
                checks.append(
                    {
                        "name": "agent-api-runtime-fingerprint",
                        "passed": bool(
                            expected
                            and actual.get("source_fingerprint") == expected.get("source_fingerprint")
                            and actual.get("configuration_fingerprint")
                            == expected.get("configuration_fingerprint")
                        ),
                    }
                )
                ready = client.get(f"http://127.0.0.1:{api_port}/ready")
                ready_payload = ready.json() if ready.status_code == 200 else {}
                capabilities = (
                    ready_payload.get("capabilities")
                    if isinstance(ready_payload, dict)
                    else None
                )
                checks.append(
                    {
                        "name": "agent-api-ready-contract",
                        "passed": bool(
                            ready.status_code == 200
                            and isinstance(ready_payload, dict)
                            and isinstance(capabilities, dict)
                            and capabilities.get("mcp") == "ok"
                        ),
                    }
                )
        except (httpx2.HTTPError, OSError, ValueError, TypeError):
            checks.extend(
                [
                    {"name": "agent-api-health", "passed": False},
                    {"name": "agent-api-runtime-fingerprint", "passed": False},
                    {"name": "agent-api-ready-contract", "passed": False},
                ]
            )

        for server in self.registry.get("server_names", []):
            port = self.ports.get(server)
            result = asyncio.run(_mcp_check(port)) if type(port) is int else {"ready": False}
            checks.append(
                {
                    "name": f"mcp:{server}",
                    "passed": bool(result.get("ready") and int(result.get("tool_count") or 0) > 0),
                    "tool_count": int(result.get("tool_count") or 0),
                }
            )
        failed = sum(not item["passed"] for item in checks)
        return {
            "passed": failed == 0,
            "check_count": len(checks),
            "failed_count": failed,
            "api": _all_checks_match(checks, lambda name: name.startswith("agent-api")),
            "mcp": _all_checks_match(checks, lambda name: name.startswith("mcp:")),
            "checks": checks,
            "release_key": release_key,
        }


def _all_checks_match(checks: Sequence[Mapping[str, Any]], predicate: Any) -> bool:
    selected = [item for item in checks if predicate(str(item.get("name") or ""))]
    return bool(selected and all(item.get("passed") is True for item in selected))


def _normalize_health_phase(value: Mapping[str, Any]) -> dict[str, Any]:
    passed = bool(value.get("passed") is True and value.get("failed_count") == 0)
    return {
        "passed": passed,
        "check_count": int(value.get("check_count") or 0),
        "failed_count": int(value.get("failed_count") or 0),
        "api": value.get("api") if isinstance(value.get("api"), Mapping) else bool(value.get("api")),
        "mcp": value.get("mcp") if isinstance(value.get("mcp"), Mapping) else bool(value.get("mcp")),
    }


def _execution_environment(
    *,
    isolation_id: str,
    manifest_sha256: str,
    service_profile: str,
) -> dict[str, Any]:
    return {
        "isolated": True,
        "production_modified": False,
        "isolation_id": isolation_id,
        "isolation_manifest_sha256": manifest_sha256,
        "service_profile": service_profile,
    }


def _failure_handling_steps() -> list[str]:
    return [
        "停止隔离实例，不触碰生产端口、生产目录或生产服务。",
        "保留隔离日志、运行时间线和失败原因，标记 actual_rollback_verified=false。",
        "复核 V1/V2 工作区与资产摘要，修复后重新创建全新的隔离运行目录。",
        "只有完整证据通过 WP4.3 校验后，才允许进入 WP3 回滚门禁评估。",
    ]


def _is_formal_release_manifest(root: Path, value: str | Path) -> bool:
    candidate = Path(value).expanduser()
    resolved = candidate.resolve() if candidate.is_absolute() else (root / candidate).resolve()
    return resolved == (root / FORMAL_RELEASE_MANIFEST).resolve()


def _validate_execution_preconditions(
    root: Path,
    *,
    current_release_manifest: str | Path | None,
    previous_stable_manifest: str | Path | None,
    isolation_manifest: str | Path,
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    blockers: list[str] = []
    git = _git_state(root)
    candidate, candidate_blockers = _inspect_candidate_inventory(root)
    blockers.extend(candidate_blockers)
    if candidate.get("git_commit") and git.get("head") != candidate.get("git_commit"):
        blockers.append("candidate_git_commit_mismatch")
    if not git.get("working_tree_clean") or candidate.get("working_tree_clean") is False:
        blockers.append("candidate_workspace_dirty")

    if current_release_manifest is not None and not _is_formal_release_manifest(
        root,
        current_release_manifest,
    ):
        blockers.append("formal_release_manifest_required")
    current_info, current_blockers, current_payload = _load_release_manifest(
        root,
        FORMAL_RELEASE_MANIFEST,
        label="formal_release_manifest",
        require_rollback=True,
    )
    blockers.extend(current_blockers)
    previous_value = previous_stable_manifest
    if previous_value is None and isinstance(current_payload, Mapping):
        rollback = current_payload.get("rollback")
        if isinstance(rollback, Mapping):
            previous_value = rollback.get("target_manifest")
    previous_info, previous_blockers, previous_payload = _load_release_manifest(
        root,
        previous_value,
        label="previous_stable_release",
        require_rollback=False,
    )
    blockers.extend(previous_blockers)
    if isinstance(current_payload, Mapping) and isinstance(previous_payload, Mapping):
        if any(
            current_payload.get(key) and current_payload.get(key) == previous_payload.get(key)
            for key in ("release_id", "git_commit", "manifest_digest")
        ):
            blockers.append("current_previous_release_not_distinct")
        previous_commit = str(previous_payload.get("git_commit") or "")
        current_commit = str(current_payload.get("git_commit") or "")
        ancestor = subprocess.run(
            ["git", "merge-base", "--is-ancestor", previous_commit, current_commit],
            cwd=root,
            capture_output=True,
            check=False,
        )
        if ancestor.returncode != 0:
            blockers.append("previous_release_not_ancestor_of_current")

    registry = _mcp_registry(root)
    isolation_info, isolation_blockers, isolation_context = _validate_isolation_manifest(
        root,
        isolation_manifest,
        registry=registry,
    )
    blockers.extend(isolation_blockers)
    isolation_root = isolation_context.get("isolation_root")
    if isinstance(isolation_root, Path):
        for name, port in (isolation_info.get("ports") or {}).items():
            if type(port) is int and _port_in_use(port):
                blockers.append("isolation_port_already_in_use")
                isolation_info.setdefault("ports_in_use", []).append(name)

    context = {
        "git": git,
        "candidate": candidate,
        "current_info": current_info,
        "current_payload": current_payload,
        "previous_info": previous_info,
        "previous_payload": previous_payload,
        "isolation_info": isolation_info,
        "isolation_context": isolation_context,
        "registry": registry,
    }
    return context, isolation_info, list(dict.fromkeys(blockers))


def run_stage20_wp4_rollback_execution(
    project_root: str | Path,
    *,
    isolation_manifest: str | Path,
    current_release_manifest: str | Path | None = None,
    previous_stable_manifest: str | Path | None = None,
    output_path: str | Path | None = None,
    adapter: IsolatedRollbackAdapter | None = None,
) -> dict[str, Any]:
    """Execute a real isolated V2 -> V1 rollback or fail closed before side effects."""
    root = Path(project_root).expanduser().resolve()
    if not root.is_dir():
        raise Stage20WP4ExecutionError("project_root_missing")
    if output_path is None:
        output = root / DEFAULT_EXECUTION_REPORT_REL
    else:
        raw_output = Path(output_path).expanduser()
        output = (
            raw_output.resolve()
            if raw_output.is_absolute()
            else (root / raw_output).resolve()
        )
    if not _path_is_within(output, root):
        raise Stage20WP4ExecutionError("execution_report_outside_project_root")

    context, isolation_info, blockers = _validate_execution_preconditions(
        root,
        current_release_manifest=current_release_manifest,
        previous_stable_manifest=previous_stable_manifest,
        isolation_manifest=isolation_manifest,
    )
    if blockers:
        return {
            "schema_version": RUNTIME_EXECUTION_SCHEMA,
            "status": "blocked",
            "ok": True,
            "executed": False,
            "actual_rollback_verified": False,
            "production_state_modified": False,
            "generated_at": _utc_now(),
            "blockers": blockers,
            "execution_report_written": False,
        }
    if output.exists():
        raise Stage20WP4ExecutionError("execution_report_already_exists")

    isolation_context = context["isolation_context"]
    isolation_root = isolation_context.get("isolation_root")
    if not isinstance(isolation_root, Path):
        raise Stage20WP4ExecutionError("isolation_root_missing")
    current_payload = context["current_payload"]
    previous_payload = context["previous_payload"]
    if not isinstance(current_payload, Mapping) or not isinstance(previous_payload, Mapping):
        raise Stage20WP4ExecutionError("release_manifest_missing")

    run_id = f"wp4-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"
    trace_id = f"trace-{run_id}"
    try:
        v2_materialized = materialize_release_workspace(
            root,
            isolation_root,
            current_payload,
            release_key="v2",
            run_id=run_id,
        )
        v1_materialized = materialize_release_workspace(
            root,
            isolation_root,
            previous_payload,
            release_key="v1",
            run_id=run_id,
        )
    except Stage20WP4ExecutionError as exc:
        return {
            "schema_version": RUNTIME_EXECUTION_SCHEMA,
            "status": "blocked",
            "ok": True,
            "executed": False,
            "actual_rollback_verified": False,
            "production_state_modified": False,
            "generated_at": _utc_now(),
            "blockers": [_safe_message(exc, [root, isolation_root])],
            "execution_report_written": False,
        }

    v2_workspace = isolation_root / "releases" / run_id / "v2"
    v1_workspace = isolation_root / "releases" / run_id / "v1"
    fixture_only = adapter is not None
    runtime_adapter: IsolatedRollbackAdapter = (
        adapter
        if adapter is not None
        else LocalStackIsolationAdapter(
            root,
            isolation_root,
            isolation_info,
        )
    )
    deployment_records: list[dict[str, Any]] = []
    switch_records: list[dict[str, Any]] = []
    rollback_records: list[dict[str, Any]] = []
    health_records: dict[str, Any] = {}
    artifact_records: dict[str, Any] = {}
    current_active: tuple[str, Path] | None = None
    failure: str | None = None
    try:
        deployment_records.append(
            {
                "step": "deploy-v2",
                "release_id": current_payload.get("release_id"),
                "result": runtime_adapter.start_release("v2", v2_workspace),
            }
        )
        if deployment_records[0]["result"].get("exit_code") != 0:
            failure = "v2_start_failed"
            raise Stage20WP4ExecutionError(failure)
        current_active = ("v2", v2_workspace)
        checked = runtime_adapter.health_check("v2", v2_workspace)
        health_records["before_rollback"] = checked
        if not checked.get("passed"):
            failure = "v2_health_check_failed"
            raise Stage20WP4ExecutionError(failure)
        switch_records.append(
            {
                "step": "switch-to-v2",
                "release_id": current_payload.get("release_id"),
                "git_commit": current_payload.get("git_commit"),
                "executed": True,
                "exit_code": deployment_records[0]["result"].get("exit_code"),
            }
        )
        rollback_records.append(
            {
                "step": "rollback-triggered",
                "from_release": current_payload.get("release_id"),
                "to_release": previous_payload.get("release_id"),
            }
        )
        stopped_v2 = runtime_adapter.stop_release("v2", v2_workspace)
        current_active = None
        rollback_records.append({"step": "stop-v2", "result": stopped_v2})
        if stopped_v2.get("exit_code") != 0:
            failure = "v2_stop_failed"
            raise Stage20WP4ExecutionError(failure)
        started_v1 = runtime_adapter.start_release("v1", v1_workspace)
        current_active = ("v1", v1_workspace)
        deployment_records.append(
            {
                "step": "deploy-v1",
                "release_id": previous_payload.get("release_id"),
                "result": started_v1,
            }
        )
        rollback_records.append({"step": "start-v1", "result": started_v1})
        if started_v1.get("exit_code") != 0:
            failure = "v1_start_failed"
            raise Stage20WP4ExecutionError(failure)
        after_health = runtime_adapter.health_check("v1", v1_workspace)
        health_records["after_rollback"] = after_health
        if not after_health.get("passed"):
            failure = "v1_health_check_failed"
            raise Stage20WP4ExecutionError(failure)

        v2_commit_check = verify_workspace_commit(root, v2_workspace, str(current_payload["git_commit"]))
        v1_commit_check = verify_workspace_commit(root, v1_workspace, str(previous_payload["git_commit"]))
        v2_asset_check = verify_manifest_assets(
            v2_workspace,
            current_payload,
            trusted_source_root=root,
        )
        v1_asset_check = verify_manifest_assets(
            v1_workspace,
            previous_payload,
            trusted_source_root=root,
        )
        artifacts = {
            "code": {
                "before": _artifact_snapshot(
                    current_payload,
                    code_sha256=_code_snapshot_sha256(root, str(current_payload["git_commit"])),
                )["code"],
                "after": _artifact_snapshot(
                    previous_payload,
                    code_sha256=_code_snapshot_sha256(root, str(previous_payload["git_commit"])),
                )["code"],
            },
            "model": {
                "before": _artifact_snapshot(
                    current_payload,
                    code_sha256=_code_snapshot_sha256(root, str(current_payload["git_commit"])),
                )["model"],
                "after": _artifact_snapshot(
                    previous_payload,
                    code_sha256=_code_snapshot_sha256(root, str(previous_payload["git_commit"])),
                )["model"],
            },
            "config": {
                "before": _artifact_snapshot(
                    current_payload,
                    code_sha256=_code_snapshot_sha256(root, str(current_payload["git_commit"])),
                )["config"],
                "after": _artifact_snapshot(
                    previous_payload,
                    code_sha256=_code_snapshot_sha256(root, str(previous_payload["git_commit"])),
                )["config"],
            },
            "data": {
                "before": _artifact_snapshot(
                    current_payload,
                    code_sha256=_code_snapshot_sha256(root, str(current_payload["git_commit"])),
                )["data"],
                "after": _artifact_snapshot(
                    previous_payload,
                    code_sha256=_code_snapshot_sha256(root, str(previous_payload["git_commit"])),
                )["data"],
            },
        }
        artifact_records = {
            "v2_commit": v2_commit_check,
            "v1_commit": v1_commit_check,
            "v2_assets": v2_asset_check,
            "v1_assets": v1_asset_check,
            "passed": bool(
                v2_commit_check.get("verified")
                and v1_commit_check.get("verified")
                and v2_asset_check.get("verified")
                and v1_asset_check.get("verified")
            ),
        }
        if not artifact_records["passed"]:
            failure = "artifact_verification_failed"
            raise Stage20WP4ExecutionError(failure)
    except BaseException as exc:
        failure = failure or _safe_message(exc, [root, isolation_root])
    finally:
        if current_active is not None:
            release_key, workspace = current_active
            try:
                rollback_records.append(
                    {
                        "step": f"cleanup-{release_key}",
                        "result": runtime_adapter.stop_release(release_key, workspace),
                    }
                )
            except BaseException:
                pass

    if failure:
        return {
            "schema_version": RUNTIME_EXECUTION_SCHEMA,
            "status": "failed",
            "ok": False,
            "executed": True,
            "fixture_only": fixture_only,
            "actual_rollback_verified": False,
            "production_state_modified": False,
            "generated_at": _utc_now(),
            "trace_ids": [trace_id],
            "failure": failure,
            "execution_report_written": False,
        }

    before_health = _normalize_health_phase(health_records["before_rollback"])
    after_health = _normalize_health_phase(health_records["after_rollback"])
    health_summary = {
        "passed": before_health["passed"] and after_health["passed"],
        "check_count": before_health["check_count"] + after_health["check_count"],
        "failed_count": before_health["failed_count"] + after_health["failed_count"],
        "before_rollback": before_health,
        "after_rollback": after_health,
    }
    config = current_payload.get("configuration") if isinstance(current_payload.get("configuration"), Mapping) else {}
    previous_config = (
        previous_payload.get("configuration")
        if isinstance(previous_payload.get("configuration"), Mapping)
        else {}
    )
    current_fp = _artifact_snapshot(
        current_payload,
        code_sha256=_code_snapshot_sha256(root, str(current_payload["git_commit"])),
    )
    previous_fp = _artifact_snapshot(
        previous_payload,
        code_sha256=_code_snapshot_sha256(root, str(previous_payload["git_commit"])),
    )
    logs_root = isolation_root / "logs"
    log_entries = {
        "deployment": _write_log(
            logs_root / "deployment.log",
            {"trace_id": trace_id, "records": deployment_records},
        ),
        "switch": _write_log(
            logs_root / "switch.log",
            {"trace_id": trace_id, "records": switch_records},
        ),
        "rollback": _write_log(
            logs_root / "rollback.log",
            {"trace_id": trace_id, "records": rollback_records},
        ),
        "health_checks": _write_log(
            logs_root / "health_checks.log",
            {"trace_id": trace_id, "records": health_records},
        ),
        "artifact_verification": _write_log(
            logs_root / "artifact_verification.log",
            {"trace_id": trace_id, "records": artifact_records},
        ),
    }
    for entry in log_entries.values():
        entry["path"] = Path(entry["path"]).relative_to(isolation_root).as_posix()

    report: dict[str, Any] = {
        "schema_version": VERIFICATION_SCHEMA,
        "status": "fixture_verified" if fixture_only else "verified",
        "mode": "isolated_fixture" if fixture_only else "isolated_real",
        "fixture_only": fixture_only,
        "actual_rollback_verified": not fixture_only,
        "production_state_modified": False,
        "generated_at": _utc_now(),
        "trace_ids": [trace_id],
        "rollback_sequence": list(ROLLBACK_SEQUENCE),
        "environment": _execution_environment(
            isolation_id=str(isolation_context.get("isolation_id") or "isolated-wp4"),
            manifest_sha256=str(isolation_context.get("manifest_sha256") or ""),
            service_profile=MINIMAL_SERVICE_PROFILE,
        ),
        "before_state": {
            "release_id": current_payload.get("release_id"),
            "git_commit": current_payload.get("git_commit"),
            "manifest_digest": current_payload.get("manifest_digest"),
            "source_sha256": current_fp["code"]["sha256"],
        },
        "switch": {
            "executed": True,
            "to_version": current_payload.get("release_id"),
            "release_key": "v2",
            "exit_code": 0,
        },
        "rollback": {
            "triggered": True,
            "executed": True,
            "completed": True,
            "from_version": current_payload.get("release_id"),
            "to_version": previous_payload.get("release_id"),
            "exit_code": 0,
        },
        "after_state": {
            "release_id": previous_payload.get("release_id"),
            "git_commit": previous_payload.get("git_commit"),
            "manifest_digest": previous_payload.get("manifest_digest"),
            "source_sha256": previous_fp["code"]["sha256"],
            "artifact_verification_passed": True,
        },
        "health_checks": health_summary,
        "artifacts": {
            "code": {
                "before": current_fp["code"],
                "after": previous_fp["code"],
            },
            "model": {
                "before": current_fp["model"],
                "after": previous_fp["model"],
            },
            "config": {
                "before": config,
                "after": previous_config,
            },
            "data": {
                "before": current_fp["data"],
                "after": previous_fp["data"],
            },
        },
        "logs": log_entries,
        "failure_handling": {
            "defined": True,
            "steps": _failure_handling_steps(),
        },
        "execution": {
            "run_id": run_id,
            "adapter": "injected_fixture" if fixture_only else "local_stack_isolation",
            "v2_workspace_sha256": v2_materialized["workspace_sha256"],
            "v1_workspace_sha256": v1_materialized["workspace_sha256"],
            "artifact_verification": artifact_records,
        },
    }
    _write_json(output, report)
    return {
        "schema_version": RUNTIME_EXECUTION_SCHEMA,
        "status": "fixture_verified" if fixture_only else "verified",
        "ok": True,
        "executed": True,
        "fixture_only": fixture_only,
        "actual_rollback_verified": not fixture_only,
        "production_state_modified": False,
        "generated_at": report["generated_at"],
        "trace_ids": [trace_id],
        "execution_report": output.relative_to(root).as_posix(),
        "execution_report_sha256": _sha256_file(output),
        "execution_report_written": True,
    }


__all__ = [
    "DEFAULT_EXECUTION_REPORT_REL",
    "EXECUTION_REPORT_NAME",
    "IsolatedRollbackAdapter",
    "LocalStackIsolationAdapter",
    "MINIMAL_SERVICE_PROFILE",
    "Stage20WP4ExecutionError",
    "materialize_release_workspace",
    "run_stage20_wp4_rollback_execution",
]
