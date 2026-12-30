from __future__ import annotations

import hashlib
import json
from pathlib import Path
import socket
import subprocess
import sys

from matcurvs_patch.runtime.release_manifest import RELEASE_SCHEMA, manifest_digest
from matcurvs_patch.runtime.stage20_wp4_evidence_closure import (
    run_stage20_wp4_evidence_closure,
)
from matcurvs_patch.runtime.stage20_wp4_executor import (
    LocalStackIsolationAdapter,
    materialize_release_workspace,
    run_stage20_wp4_rollback_execution,
)
from matcurvs_patch.runtime.stage20_wp4_isolation import (
    allocate_isolated_ports,
    prepare_stage20_wp4_isolation_environment,
    run_stage20_wp4_isolation_preflight,
    verify_manifest_assets,
    verify_workspace_commit,
)
from matcurvs_patch.runtime.stage20_release_candidate import INVENTORY_SCHEMA
from matcurvs_patch.runtime.stage20_wp4_rollback import (
    ISOLATION_SCHEMA,
    VERIFICATION_NAME,
    _validate_isolation_manifest,
    run_stage20_wp4_audit,
)


def _run_git(root: Path, *args: str) -> str:
    completed = subprocess.run(
        ["git", *args],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    )
    return completed.stdout.rstrip("\n")


def _write(path: Path, content: str | bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content, encoding="utf-8")


def _write_json(path: Path, payload: object) -> None:
    _write(path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _canonical_digest(payload: object) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return _sha256(encoded)


def _file_entry(root: Path, relative: str, name: str | None = None) -> dict[str, str]:
    return {
        "name": name or Path(relative).name,
        "path": relative,
        "sha256": _sha256((root / relative).read_bytes()),
    }


def _release_manifest(
    root: Path,
    *,
    release_id: str,
    git_commit: str,
    previous_manifest: str | None = None,
    previous_release: str | None = None,
    previous_commit: str | None = None,
) -> dict[str, object]:
    config = _file_entry(root, "config.json", "runtime_config")
    config["version"] = f"sha256:{config['sha256'][:16]}"
    payload: dict[str, object] = {
        "schema_version": RELEASE_SCHEMA,
        "release_id": release_id,
        "created_at": "2026-12-28T00:00:00+00:00",
        "git_commit": git_commit,
        "configuration": config,
        "models": [
            {
                "model_id": "fixture-model",
                "version": "fixture",
                "sha256": _sha256((root / "models/model.pt").read_bytes()),
                "path": "models/model.pt",
                "verification_status": "verified",
            }
        ],
        "data_manifests": [_file_entry(root, "data/data_manifest.json")],
        "environment": {
            "python_version": "3.12",
            "platform": "Linux",
            "executable": "python",
            "dependencies": [_file_entry(root, "deploy/requirements-core.txt")],
        },
        "evaluation_reports": [_file_entry(root, "data/eval.json")],
        "known_issues": [],
        "rollback": {
            "target_release": previous_release,
            "target_git_commit": previous_commit,
            "target_manifest": previous_manifest,
            "executable": bool(previous_manifest),
            "validated": bool(previous_manifest),
            "steps": ["部署 V1 并执行健康检查"],
        },
    }
    payload["manifest_digest"] = manifest_digest(payload)
    return payload


def _candidate_inventory(root: Path, git_commit: str) -> dict[str, object]:
    source = (root / "agent/api.py").read_bytes()
    payload: dict[str, object] = {
        "schema_version": INVENTORY_SCHEMA,
        "candidate_id": "rc-wp4-execution-fixture",
        "candidate_kind": "release_candidate",
        "official": False,
        "release_manifest": False,
        "release_ready": False,
        "git": {
            "available": True,
            "head": git_commit,
            "branch": "main",
            "working_tree_clean": True,
        },
        "assets": [
            {
                "asset_id": "source:workspace",
                "asset_type": "source_snapshot",
                "version": f"git:{git_commit}",
                "source": "git:main",
                "path": ".",
                "external_reference": f"git-commit:{git_commit}",
                "sha256": _sha256(source),
                "size": len(source),
                "verification_status": "verified_worktree_manifest",
                "authorization_status": "repository_license",
                "evidence_reference": "agent/api.py",
                "release_eligible": False,
                "required_for_release": True,
                "details": {},
            }
        ],
        "summary": {"asset_count": 1},
    }
    payload["candidate_digest"] = _canonical_digest(payload)
    return payload


def _commit_all(root: Path, message: str) -> str:
    _run_git(root, "add", ".")
    _run_git(root, "commit", "-q", "-m", message)
    return _run_git(root, "rev-parse", "HEAD")


def _init_project(tmp_path: Path) -> Path:
    root = tmp_path / "project"
    root.mkdir()
    _run_git(root, "init", "-q")
    _run_git(root, "config", "user.name", "WP4 Execution Test")
    _run_git(root, "config", "user.email", "wp4-exec@example.invalid")
    _write(
        root / ".gitignore",
        "/docs/release/\n/data/release_manifest.json\n/data/releases/\n/data/runtime/\n",
    )
    _write(root / "agent/api.py", 'VERSION = "v1"\n')
    _write(root / "config.json", '{"runtime": "v1"}\n')
    _write(root / "models/model.pt", b"model-v1")
    _write(root / "data/data_manifest.json", '{"dataset": "v1"}\n')
    _write(root / "data/eval.json", '{"summary": "v1"}\n')
    _write(root / "deploy/requirements-core.txt", "pytest>=8\n")
    _write_json(
        root / "deploy/mcp_registry.json",
        {
            "version": 1,
            "servers": [
                {
                    "name": "materials-literature",
                    "module": "mcp_servers.literature",
                    "port": 8106,
                    "http_path": "/mcp",
                    "tools": [{"name": "search_literature_tool"}],
                }
            ],
        },
    )
    _write(
        root / "scripts/local_stack.sh",
        "\n".join(
            [
                "#!/usr/bin/env bash",
                'ROOT="${MATERIAL_AGENT_STACK_ROOT:-$ROOT}"',
                'PID_DIR="${MATERIAL_AGENT_PID_DIR:-$ROOT/data/runtime/pids}"',
                'LOG_DIR="${MATERIAL_AGENT_LOG_DIR:-$ROOT/data/logs}"',
                'RUNTIME_DIR="${MATERIAL_AGENT_RUNTIME_DIR:-$ROOT/data/runtime}"',
                'AGENT_PORT="${MATERIAL_AGENT_AGENT_PORT:-8090}"',
                'PUBLIC_API_PORT="${MATERIAL_AGENT_PUBLIC_API_PORT:-8091}"',
                'MCP_PORTS="${MATERIAL_AGENT_MCP_PORTS_JSON:-}"',
                'printf "isolated fixture\\n"',
            ]
        )
        + "\n",
    )
    return root


def _fixture_release(tmp_path: Path) -> dict[str, object]:
    root = _init_project(tmp_path)
    v1_commit = _commit_all(root, "release v1")
    v1_manifest = _release_manifest(
        root,
        release_id="release-v1",
        git_commit=v1_commit,
    )
    v1_manifest_path = root / "data/releases/v1.json"
    _write_json(v1_manifest_path, v1_manifest)

    _write(root / "agent/api.py", 'VERSION = "v2"\n')
    _write(root / "config.json", '{"runtime": "v2"}\n')
    _write(root / "models/model.pt", b"model-v2")
    _write(root / "data/data_manifest.json", '{"dataset": "v2"}\n')
    _write(root / "data/eval.json", '{"summary": "v2"}\n')
    v2_commit = _commit_all(root, "release v2")
    v2_manifest = _release_manifest(
        root,
        release_id="release-v2",
        git_commit=v2_commit,
        previous_manifest="data/releases/v1.json",
        previous_release="release-v1",
        previous_commit=v1_commit,
    )
    _write_json(root / "data/release_manifest.json", v2_manifest)
    _write_json(
        root / "docs/release/stage20/release_candidate_inventory.json",
        _candidate_inventory(root, v2_commit),
    )

    isolation_root = tmp_path / "isolated"
    for name in ("runtime", "pids", "logs", "sockets", "data", "config"):
        (isolation_root / name).mkdir(parents=True, exist_ok=True)
    registry = {
        "server_names": ["materials-literature"],
        "ports": [8106],
    }
    ports = allocate_isolated_ports(registry, port_base=22000)
    isolation_manifest = {
        "schema_version": ISOLATION_SCHEMA,
        "isolation_id": "isolated-wp4-execution-fixture",
        "isolation_root": str(isolation_root),
        "ports": ports,
        "paths": {
            "runtime": "runtime",
            "pids": "pids",
            "logs": "logs",
            "sockets": "sockets",
            "data": "data",
            "config": "config",
        },
        "production_write_access": False,
    }
    isolation_manifest_path = root / "data/releases/isolation.json"
    _write_json(isolation_manifest_path, isolation_manifest)
    return {
        "root": root,
        "v1_commit": v1_commit,
        "v2_commit": v2_commit,
        "isolation_root": isolation_root,
        "isolation_manifest": isolation_manifest,
        "isolation_manifest_path": isolation_manifest_path,
    }


class _FakeAdapter:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def start_release(self, release_key: str, workspace: Path) -> dict[str, object]:
        self.calls.append(("start", release_key))
        return {"exit_code": 0, "output": "ok"}

    def stop_release(self, release_key: str, workspace: Path) -> dict[str, object]:
        self.calls.append(("stop", release_key))
        return {"exit_code": 0, "output": "ok"}

    def health_check(self, release_key: str, workspace: Path) -> dict[str, object]:
        self.calls.append(("health", release_key))
        return {
            "passed": True,
            "check_count": 9,
            "failed_count": 0,
            "api": True,
            "mcp": True,
        }


def _port_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.2)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def _write_minimal_isolated_stack(root: Path) -> None:
    _write(root / "agent/__init__.py", "")
    _write(
        root / "agent/runtime_contract.py",
        "\n".join(
            [
                "from __future__ import annotations",
                "import hashlib",
                "from pathlib import Path",
                "ROOT = Path(__file__).resolve().parents[1]",
                "def build_runtime_fingerprints(root: Path | None = None) -> dict[str, str]:",
                "    target = Path(root or ROOT).resolve()",
                "    return {",
                "        'source_fingerprint': hashlib.sha256((target / 'agent/runtime_contract.py').read_bytes()).hexdigest(),",
                "        'configuration_fingerprint': hashlib.sha256((target / 'config.json').read_bytes()).hexdigest(),",
                "    }",
                "",
            ]
        ),
    )
    _write(root / "config.json", '{"fixture": "isolated"}\n')
    _write(
        root / "scripts/local_stack.sh",
        "\n".join(
            [
                "#!/usr/bin/env bash",
                "set -euo pipefail",
                'ROOT="${MATERIAL_AGENT_STACK_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"',
                'PYTHON="${MATERIAL_AGENT_PYTHON:-python3}"',
                'exec "$PYTHON" "$ROOT/scripts/mini_stack.py" "$@"',
                "",
            ]
        ),
    )
    (root / "scripts/local_stack.sh").chmod(0o755)
    _write(
        root / "scripts/mini_stack.py",
        r'''from __future__ import annotations
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _pid_dir() -> Path:
    path = Path(os.environ["MATERIAL_AGENT_PID_DIR"])
    path.mkdir(parents=True, exist_ok=True)
    return path


def _log_dir() -> Path:
    path = Path(os.environ["MATERIAL_AGENT_LOG_DIR"])
    path.mkdir(parents=True, exist_ok=True)
    return path


def _wait_port(port: int, timeout: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.2)
            if sock.connect_ex(("127.0.0.1", port)) == 0:
                return True
        time.sleep(0.05)
    return False


def _launch(name: str, args: list[str], port: int) -> None:
    log_path = _log_dir() / f"{name}.log"
    with log_path.open("ab") as log_handle:
        process = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), *args],
            cwd=ROOT,
            env=os.environ.copy(),
            stdin=subprocess.DEVNULL,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    (_pid_dir() / f"{name}.pid").write_text(str(process.pid), encoding="utf-8")
    if not _wait_port(port):
        raise RuntimeError(f"fixture service failed to start: {name}:{port}")


def start() -> int:
    ports = json.loads(os.environ["MATERIAL_AGENT_MCP_PORTS_JSON"])
    if not isinstance(ports, dict) or not ports:
        raise RuntimeError("fixture MCP port map is empty")
    api_port = int(os.environ["MATERIAL_AGENT_AGENT_PORT"])
    _launch("agent-api", ["api", str(api_port)], api_port)
    for name, port in sorted(ports.items()):
        _launch(f"mcp-{name}", ["mcp", str(int(port))], int(port))
    return 0


def stop() -> int:
    pids: list[int] = []
    for pid_file in _pid_dir().glob("*.pid"):
        try:
            pid = int(pid_file.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            pid_file.unlink(missing_ok=True)
            continue
        pids.append(pid)
        try:
            os.killpg(os.getpgid(pid), signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            pass
        pid_file.unlink(missing_ok=True)
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and any(Path(f"/proc/{pid}").exists() for pid in pids):
        time.sleep(0.05)
    for pid in pids:
        if Path(f"/proc/{pid}").exists():
            try:
                os.killpg(os.getpgid(pid), signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
    return 0


def api_server(port: int) -> int:
    import hashlib
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from agent.runtime_contract import build_runtime_fingerprints

    fingerprints = build_runtime_fingerprints(ROOT)

    class Handler(BaseHTTPRequestHandler):
        def _json(self, payload: dict) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._json({"status": "ok"})
            elif self.path == "/version":
                self._json({"runtime_contract": fingerprints})
            elif self.path == "/ready":
                self._json({
                    "ready": False,
                    "core_ready": False,
                    "capabilities": {"mcp": "ok"},
                    "gpu_integrity": "not_applicable",
                })
            else:
                self.send_error(404)

        def log_message(self, format: str, *args: object) -> None:
            return

    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
    return 0


def mcp_server(port: int) -> int:
    import uvicorn
    from mcp.server.mcpserver import MCPServer

    server = MCPServer("wp4-fixture")

    @server.tool()
    def ping() -> dict[str, bool]:
        """Return a deterministic smoke-test result."""
        return {"ok": True}

    app = server.streamable_http_app(streamable_http_path="/mcp", stateless_http=True)
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="error")
    return 0


def main() -> int:
    action = sys.argv[1] if len(sys.argv) > 1 else ""
    if action == "start":
        return start()
    if action == "stop":
        return stop()
    if action == "api":
        return api_server(int(sys.argv[2]))
    if action == "mcp":
        return mcp_server(int(sys.argv[2]))
    raise SystemExit(f"unsupported action: {action}")


if __name__ == "__main__":
    raise SystemExit(main())
''',
    )


def test_wp4_isolation_prepare_creates_disjoint_environment(tmp_path: Path) -> None:
    root = _init_project(tmp_path)
    _commit_all(root, "fixture")
    isolation_root = tmp_path / "wp4-isolated"

    report = prepare_stage20_wp4_isolation_environment(
        root,
        isolation_root=isolation_root,
        manifest_output=Path("data/runtime/wp4/isolation.json"),
        port_base=23000,
    )

    assert report["status"] == "isolation_environment_prepared"
    assert report["production_state_modified"] is False
    manifest_path = root / "data/runtime/wp4/isolation.json"
    assert manifest_path.is_file()
    assert report["manifest_sha256"] == _sha256(manifest_path.read_bytes())
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == ISOLATION_SCHEMA
    assert payload["production_write_access"] is False
    checks, blockers, context = _validate_isolation_manifest(
        root,
        manifest_path,
        registry={"server_names": ["materials-literature"], "ports": [8106]},
    )
    assert blockers == []
    assert checks["ready"] is True
    assert context["isolation_root"] == isolation_root.resolve()
    assert not (root / "data/runtime/wp4/isolation.json").resolve().is_relative_to(isolation_root)


def test_wp4_isolation_preflight_uses_builtin_runtime_overrides(tmp_path: Path) -> None:
    fixture = _fixture_release(tmp_path)
    root = fixture["root"]
    isolation_root = fixture["isolation_root"]
    assert isinstance(root, Path) and isinstance(isolation_root, Path)

    preflight = run_stage20_wp4_isolation_preflight(
        root,
        isolation_root=isolation_root,
    )

    assert preflight["local_stack"]["supports_builtin_isolation"] is True
    assert preflight["isolation"]["disjoint_from_project"] is True
    assert preflight["isolation"]["port_plan_ok"] is True
    assert preflight["production_state_modified"] is False
    assert "v2_workspace_missing" in preflight["blockers"]
    assert "v1_workspace_missing" in preflight["blockers"]


def test_wp4_workspace_commit_verification_detects_modified_code(tmp_path: Path) -> None:
    fixture = _fixture_release(tmp_path)
    root = fixture["root"]
    isolation_root = fixture["isolation_root"]
    commit = str(fixture["v2_commit"])
    assert isinstance(root, Path) and isinstance(isolation_root, Path)
    manifest = json.loads(
        (root / "data/release_manifest.json").read_text(encoding="utf-8")
    )
    staged = materialize_release_workspace(
        root,
        isolation_root,
        manifest,
        release_key="v2",
        run_id="workspace-test",
    )
    workspace = isolation_root / "releases" / "workspace-test" / "v2"
    assert staged["staged_assets_verified"] is True
    assert verify_workspace_commit(root, workspace, commit)["verified"] is True

    _write(workspace / "agent/api.py", 'VERSION = "tampered"\n')
    checked = verify_workspace_commit(root, workspace, commit)
    assert checked["verified"] is False
    assert "agent/api.py" in checked["mismatched_paths"]


def test_wp4_injected_adapter_is_fixture_and_cannot_close_gate(
    tmp_path: Path,
) -> None:
    fixture = _fixture_release(tmp_path)
    root = fixture["root"]
    isolation_manifest = fixture["isolation_manifest_path"]
    assert isinstance(root, Path) and isinstance(isolation_manifest, Path)
    adapter = _FakeAdapter()

    result = run_stage20_wp4_rollback_execution(
        root,
        isolation_manifest=isolation_manifest,
        adapter=adapter,
    )

    assert result["status"] == "fixture_verified"
    assert result["fixture_only"] is True
    assert result["actual_rollback_verified"] is False
    assert result["production_state_modified"] is False
    assert adapter.calls == [
        ("start", "v2"),
        ("health", "v2"),
        ("stop", "v2"),
        ("start", "v1"),
        ("health", "v1"),
        ("stop", "v1"),
    ]
    raw_path = root / result["execution_report"]
    raw = json.loads(raw_path.read_text(encoding="utf-8"))
    assert raw["fixture_only"] is True
    assert raw["mode"] == "isolated_fixture"
    assert raw["actual_rollback_verified"] is False
    assert set(raw["artifacts"]) == {"code", "model", "config", "data"}
    assert raw["health_checks"]["passed"] is True

    closure = run_stage20_wp4_evidence_closure(
        root,
        execution_report=raw_path,
        isolation_manifest=isolation_manifest,
        output_dir=Path("docs/release/stage20/wp4_rollback/verification_run"),
        run_wp3=True,
    )

    assert closure["status"] == "wp4_evidence_blocked"
    assert closure["wp4_verified"] is False
    assert closure["wp3_audited"] is False
    assert closure["release_ready"] is False
    assert closure["verification"]["valid"] is False
    assert "execution_report_is_fixture" in closure["blockers"]
    assert not (
        root
        / "docs/release/stage20/wp4_rollback/verification_run"
        / VERIFICATION_NAME
    ).exists()


def test_wp4_execution_fails_closed_without_formal_release(tmp_path: Path) -> None:
    fixture = _fixture_release(tmp_path)
    root = fixture["root"]
    isolation_manifest = fixture["isolation_manifest_path"]
    assert isinstance(root, Path) and isinstance(isolation_manifest, Path)
    (root / "data/release_manifest.json").unlink()

    result = run_stage20_wp4_rollback_execution(
        root,
        isolation_manifest=isolation_manifest,
        adapter=_FakeAdapter(),
    )

    assert result["status"] == "blocked"
    assert result["executed"] is False
    assert result["actual_rollback_verified"] is False
    assert "formal_release_manifest_missing" in result["blockers"]
    assert not (
        root / "docs/release/stage20/wp4_rollback/wp4_execution_evidence.json"
    ).exists()


def test_wp4_audit_rejects_executor_fixture_evidence_in_fresh_output_dir(
    tmp_path: Path,
) -> None:
    fixture = _fixture_release(tmp_path)
    root = fixture["root"]
    isolation_manifest = fixture["isolation_manifest_path"]
    assert isinstance(root, Path) and isinstance(isolation_manifest, Path)
    result = run_stage20_wp4_rollback_execution(
        root,
        isolation_manifest=isolation_manifest,
        adapter=_FakeAdapter(),
    )
    assert result["status"] == "fixture_verified"

    audit = run_stage20_wp4_audit(
        root,
        output_dir=root / "docs/release/stage20/wp4_rollback/direct_audit",
        isolation_manifest=isolation_manifest,
        execution_report=root / result["execution_report"],
    )

    assert audit["status"] == "wp4_real_rollback_blocked"
    assert audit["actual_rollback_verified"] is False
    assert audit["release_ready"] is False
    assert audit["production_state_modified"] is False
    assert "execution_report_is_fixture" in audit["blocking_findings"]


def test_wp4_execution_rejects_nonformal_release_override(tmp_path: Path) -> None:
    fixture = _fixture_release(tmp_path)
    root = fixture["root"]
    isolation_manifest = fixture["isolation_manifest_path"]
    assert isinstance(root, Path) and isinstance(isolation_manifest, Path)
    candidate = root / "data/releases/candidate_override.json"
    candidate.write_bytes((root / "data/release_manifest.json").read_bytes())
    (root / "data/release_manifest.json").unlink()

    result = run_stage20_wp4_rollback_execution(
        root,
        isolation_manifest=isolation_manifest,
        current_release_manifest=candidate,
        adapter=_FakeAdapter(),
    )

    assert result["status"] == "blocked"
    assert result["executed"] is False
    assert result["actual_rollback_verified"] is False
    assert "formal_release_manifest_required" in result["blockers"]
    assert "formal_release_manifest_missing" in result["blockers"]
    assert not (
        root / "docs/release/stage20/wp4_rollback/wp4_execution_evidence.json"
    ).exists()


def test_wp4_materialize_accepts_only_verified_model_symlinks(tmp_path: Path) -> None:
    root = _init_project(tmp_path)
    (root / "models/model.pt").unlink()
    commit = _commit_all(root, "source without external model asset")
    (root / "models/model.pt").write_bytes(b"model-v1")
    manifest = _release_manifest(
        root,
        release_id="release-v1",
        git_commit=commit,
    )
    isolation_root = tmp_path / "isolated"
    (isolation_root / "releases").mkdir(parents=True)

    staged = materialize_release_workspace(
        root,
        isolation_root,
        manifest,
        release_key="v1",
        run_id="symlink-test",
    )

    workspace = isolation_root / "releases" / "symlink-test" / "v1"
    staged_model = workspace / "models/model.pt"
    assert staged["staged_assets_verified"] is True
    assert staged_model.is_symlink()
    assert staged_model.resolve() == (root / "models/model.pt").resolve()
    assert verify_manifest_assets(workspace, manifest)["verified"] is False
    assert verify_manifest_assets(
        workspace,
        manifest,
        trusted_source_root=root,
    )["verified"] is True
    assert (root / "models/model.pt").read_bytes() == b"model-v1"

    alternate = tmp_path / "alternate-model.pt"
    alternate.write_bytes(b"alternate")
    staged_model.unlink()
    staged_model.symlink_to(alternate)
    rejected = verify_manifest_assets(
        workspace,
        manifest,
        trusted_source_root=root,
    )
    assert rejected["verified"] is False
    assert rejected["models"]["unsafe_links"] == ["models/model.pt"]


def test_local_stack_isolation_adapter_smoke_without_production_paths(
    tmp_path: Path,
) -> None:
    root = tmp_path / "mini-stack"
    root.mkdir()
    _write_minimal_isolated_stack(root)
    server_names = [
        "materials-literature",
        "materials-property",
        "materials-structure",
        "materials-calc",
        "matcurvs",
        "materials-document",
        "materials-eln",
    ]
    registry = {
        "version": 1,
        "servers": [
            {
                "name": name,
                "module": f"mcp_servers.fixture_{index}",
                "port": 8103 + index,
                "http_path": "/mcp",
                "tools": [{"name": "ping"}],
            }
            for index, name in enumerate(server_names)
        ],
    }
    _write_json(root / "deploy/mcp_registry.json", registry)
    ports = allocate_isolated_ports(registry, port_base=25000)
    isolation_root = tmp_path / "mini-isolated"
    for name in ("runtime", "pids", "logs", "sockets", "data", "config"):
        (isolation_root / name).mkdir(parents=True, exist_ok=True)
    isolation_manifest = {
        "schema_version": ISOLATION_SCHEMA,
        "isolation_id": "mini-smoke",
        "isolation_root": str(isolation_root),
        "ports": ports,
        "paths": {
            "runtime": "runtime",
            "pids": "pids",
            "logs": "logs",
            "sockets": "sockets",
            "data": "data",
            "config": "config",
        },
        "production_write_access": False,
    }
    adapter = LocalStackIsolationAdapter(root, isolation_root, isolation_manifest)
    stop_result: dict[str, object] = {}
    try:
        started = adapter.start_release("v2", root)
        assert started["exit_code"] == 0, started
        health = adapter.health_check("v2", root)
        assert health["passed"] is True, health
        assert health["api"] is True
        assert health["mcp"] is True
        assert health["check_count"] == 3 + len(server_names)
        assert not (root / "data/runtime").exists()
        assert (isolation_root / "pids/v2/agent-api.pid").is_file()
        assert (isolation_root / "logs/services/v2/agent-api.log").is_file()
        for name in server_names:
            assert ports[name] not in {ports["agent_api"], ports["public_api"], ports["llama_server"]}
            assert (isolation_root / f"pids/v2/mcp-{name}.pid").is_file()
            assert (isolation_root / f"logs/services/v2/mcp-{name}.log").is_file()
            assert _port_open(ports[name])
        assert _port_open(ports["agent_api"])
    finally:
        stop_result = adapter.stop_release("v2", root)

    assert stop_result["exit_code"] == 0, stop_result
    assert stop_result["ports_released"] is True
    assert stop_result["ports_still_in_use"] == []
    assert not any(_port_open(port) for port in ports.values())
    assert not list((isolation_root / "pids/v2").glob("*.pid"))
