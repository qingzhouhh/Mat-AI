from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess

import pytest

from matcurvs_patch.runtime.release_manifest import RELEASE_SCHEMA, manifest_digest
from matcurvs_patch.runtime.stage20_release_candidate import INVENTORY_SCHEMA
from matcurvs_patch.runtime.stage20_stage8_gate_closure import (
    _validate_wp4_rollback_report,
)
from matcurvs_patch.runtime.stage20_wp4_rollback import (
    AUDIT_NAME,
    CONTRACT_NAME,
    DEFAULT_OUTPUT_DIR_REL,
    ISOLATION_SCHEMA,
    READINESS_MD_NAME,
    VERIFICATION_NAME,
    VERIFICATION_SCHEMA,
    Stage20WP4RollbackError,
    run_stage20_wp4_audit,
    validate_stage20_wp4_audit_report,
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
    payload = (root / relative).read_bytes()
    return {
        "name": name or Path(relative).name,
        "path": relative,
        "sha256": _sha256(payload),
    }


def _candidate_inventory(root: Path, *, git_commit: str) -> dict[str, object]:
    api_payload = (root / "agent/api.py").read_bytes()
    asset = {
        "asset_id": "source:workspace",
        "asset_type": "source_snapshot",
        "version": f"git:{git_commit}",
        "source": "git:main",
        "path": ".",
        "external_reference": f"git-commit:{git_commit}",
        "sha256": _sha256(api_payload),
        "size": len(api_payload),
        "verification_status": "verified_worktree_manifest",
        "authorization_status": "repository_license",
        "evidence_reference": "agent/api.py",
        "release_eligible": False,
        "required_for_release": True,
        "details": {},
    }
    payload: dict[str, object] = {
        "schema_version": INVENTORY_SCHEMA,
        "candidate_id": "rc-wp4-fixture",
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
        "assets": [asset],
        "summary": {"asset_count": 1},
    }
    payload["candidate_digest"] = _canonical_digest(payload)
    return payload


def _init_project(tmp_path: Path) -> Path:
    root = tmp_path / "project"
    root.mkdir()
    _run_git(root, "init", "-q")
    _run_git(root, "config", "user.name", "WP4 Test")
    _run_git(root, "config", "user.email", "wp4@example.invalid")
    _write(
        root / ".gitignore",
        "/docs/release/\n/data/release_manifest.json\n/data/releases/\n",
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
                    "tools": [{"name": "search_literature"}],
                }
            ],
        },
    )
    _write(
        root / "scripts/local_stack.sh",
        "\n".join([
            "#!/usr/bin/env bash",
            'ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"',
            'PID_DIR="$ROOT/data/runtime/pids"',
            'LOG_DIR="$ROOT/data/logs"',
            'MODE_FILE="$ROOT/data/runtime/stack.mode"',
            'socket_path="$ROOT/data/runtime/ocr-paddle.sock"',
            'PUBLIC_API_PORT="${MATERIAL_AGENT_PUBLIC_API_PORT:-8091}"',
            'start_mcp literature 8106',
            'python -m uvicorn agent.api:app --port 8090',
        ]) + "\n",
    )
    return root


def _commit_all(root: Path, message: str) -> str:
    _run_git(root, "add", ".")
    _run_git(root, "commit", "-q", "-m", message)
    return _run_git(root, "rev-parse", "HEAD")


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
    model_payload = (root / "models/model.pt").read_bytes()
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
                "sha256": _sha256(model_payload),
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
            "steps": ["切换到目标版本并执行健康检查"],
        },
    }
    payload["manifest_digest"] = manifest_digest(payload)
    return payload


def _verified_project(tmp_path: Path) -> dict[str, object]:
    root = _init_project(tmp_path)
    v1_commit = _commit_all(root, "release v1")
    v1_manifest_path = root / "data/releases/v1.json"
    v1_manifest = _release_manifest(
        root,
        release_id="release-v1",
        git_commit=v1_commit,
    )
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

    isolation_root = tmp_path / "isolated"
    for name in ("runtime", "pids", "logs", "sockets", "data", "config"):
        (isolation_root / name).mkdir(parents=True, exist_ok=True)
    logs: dict[str, dict[str, str]] = {}
    for kind in (
        "deployment",
        "switch",
        "rollback",
        "health_checks",
        "artifact_verification",
    ):
        payload = f"{kind}-log\n".encode("utf-8")
        _write(isolation_root / "logs" / f"{kind}.log", payload)
        logs[kind] = {
            "path": f"logs/{kind}.log",
            "sha256": _sha256(payload),
        }
    isolation_manifest = {
        "schema_version": ISOLATION_SCHEMA,
        "isolation_id": "isolated-wp4-fixture",
        "isolation_root": str(isolation_root),
        "ports": {
            "agent_api": 18090,
            "materials-literature": 18106,
        },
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
    isolation_path = root / "data/releases/isolation.json"
    _write_json(isolation_path, isolation_manifest)

    execution_report = {
        "schema_version": VERIFICATION_SCHEMA,
        "status": "verified",
        "mode": "isolated_real",
        "fixture_only": False,
        "actual_rollback_verified": True,
        "production_state_modified": False,
        "environment": {
            "isolated": True,
            "production_modified": False,
            "isolation_id": "isolated-wp4-fixture",
            "isolation_manifest_sha256": _sha256(isolation_path.read_bytes()),
        },
        "before_state": {
            "release_id": "release-v2",
            "git_commit": v2_commit,
            "manifest_digest": v2_manifest["manifest_digest"],
            "source_sha256": _sha256((root / "agent/api.py").read_bytes()),
        },
        "switch": {
            "executed": True,
            "to_version": "release-v2",
            "exit_code": 0,
        },
        "rollback": {
            "triggered": True,
            "executed": True,
            "completed": True,
            "from_version": "release-v2",
            "to_version": "release-v1",
            "exit_code": 0,
        },
        "after_state": {
            "release_id": "release-v1",
            "git_commit": v1_commit,
            "manifest_digest": v1_manifest["manifest_digest"],
            "artifact_verification_passed": True,
        },
        "health_checks": {
            "passed": True,
            "check_count": 6,
            "failed_count": 0,
            "before_rollback": {
                "passed": True,
                "check_count": 3,
                "failed_count": 0,
                "api": True,
                "mcp": True,
            },
            "after_rollback": {
                "passed": True,
                "check_count": 3,
                "failed_count": 0,
                "api": True,
                "mcp": True,
            },
        },
        "artifacts": {
            "code": {
                "before": {
                    "git_commit": v2_commit,
                    "sha256": _sha256((root / "agent/api.py").read_bytes()),
                },
                "after": {
                    "git_commit": v1_commit,
                    "sha256": _sha256(b'VERSION = "v1"\n'),
                },
            },
            "model": {
                "before": {"sha256": _sha256(b"model-v2")},
                "after": {"sha256": _sha256(b"model-v1")},
            },
            "config": {
                "before": {"sha256": _sha256(b'{"runtime": "v2"}\n')},
                "after": {"sha256": _sha256(b'{"runtime": "v1"}\n')},
            },
            "data": {
                "before": {"sha256": _sha256(b'{"dataset": "v2"}\n')},
                "after": {"sha256": _sha256(b'{"dataset": "v1"}\n')},
            },
        },
        "logs": logs,
        "trace_ids": ["trace-wp4-001"],
        "failure_handling": {
            "defined": True,
            "steps": ["停止隔离实例", "保留失败日志", "恢复隔离快照"],
        },
    }
    execution_path = root / "data/releases/execution.json"
    _write_json(execution_path, execution_report)
    _write_json(
        root / "docs/release/stage20/release_candidate_inventory.json",
        _candidate_inventory(root, git_commit=v2_commit),
    )
    return {
        "root": root,
        "isolation_root": isolation_root,
        "isolation_path": isolation_path,
        "execution_path": execution_path,
        "execution_report": execution_report,
        "v1_commit": v1_commit,
        "v2_commit": v2_commit,
    }


def test_wp4_blocks_without_release_previous_isolation_or_execution(
    tmp_path: Path,
) -> None:
    root = _init_project(tmp_path)
    head = _commit_all(root, "initial")
    _write_json(
        root / "docs/release/stage20/release_candidate_inventory.json",
        _candidate_inventory(root, git_commit=head),
    )
    before_production_file = (root / "agent/api.py").read_bytes()

    report = run_stage20_wp4_audit(root)

    assert report["ok"] is True
    assert report["status"] == "wp4_real_rollback_blocked"
    assert report["wp4_completed"] is False
    assert report["actual_rollback_verified"] is False
    assert report["fixture_only"] is False
    assert report["mode"] == "blocked"
    assert report["release_ready"] is False
    assert report["production_state_modified"] is False
    assert report["local_stack_isolation"]["supports_builtin_isolation"] is False
    assert "formal_release_manifest_missing" in report["blocking_findings"]
    assert "previous_stable_release_missing" in report["blocking_findings"]
    assert "isolation_manifest_missing" in report["blocking_findings"]
    assert "execution_report_missing" in report["blocking_findings"]
    assert _run_git(root, "rev-parse", "HEAD") == head
    assert _run_git(root, "status", "--porcelain") == ""
    assert (root / "agent/api.py").read_bytes() == before_production_file

    output_dir = root / DEFAULT_OUTPUT_DIR_REL
    for name in (READINESS_MD_NAME, AUDIT_NAME, CONTRACT_NAME):
        assert (output_dir / name).is_file()
    assert not (output_dir / VERIFICATION_NAME).exists()
    assert str(root) not in json.dumps(report, ensure_ascii=False)
    assert validate_stage20_wp4_audit_report(report, root=root)["ok"] is True


def test_wp4_verifies_only_complete_isolated_rollback_evidence(
    tmp_path: Path,
) -> None:
    fixture = _verified_project(tmp_path)
    root = fixture["root"]
    assert isinstance(root, Path)
    before_head = _run_git(root, "rev-parse", "HEAD")

    report = run_stage20_wp4_audit(
        root,
        isolation_manifest=fixture["isolation_path"],
        execution_report=fixture["execution_path"],
    )

    assert report["ok"] is True
    assert report["status"] == "verified"
    assert report["wp4_completed"] is True
    assert report["actual_rollback_verified"] is True
    assert report["fixture_only"] is False
    assert report["mode"] == "isolated_real"
    assert report["release_ready"] is False
    assert report["blocking_findings"] == []
    assert report["environment"]["isolated"] is True
    assert report["before_state"]["release_id"] == "release-v2"
    assert report["after_state"]["release_id"] == "release-v1"
    assert report["health_checks"]["passed"] is True
    assert set(report["artifacts"]) == {"code", "model", "config", "data"}
    assert report["trace_ids"] == ["trace-wp4-001"]

    verification_path = root / DEFAULT_OUTPUT_DIR_REL / VERIFICATION_NAME
    assert verification_path.is_file()
    verification = json.loads(verification_path.read_text(encoding="utf-8"))
    checks, blockers = _validate_wp4_rollback_report(
        root,
        verification_path.relative_to(root).as_posix(),
    )
    assert blockers == []
    assert checks["verified"] is True
    assert _run_git(root, "rev-parse", "HEAD") == before_head
    assert _run_git(root, "status", "--porcelain") == ""
    assert str(root) not in json.dumps(verification, ensure_ascii=False)


def test_wp4_rejects_fixture_only_rollback_report(tmp_path: Path) -> None:
    fixture = _verified_project(tmp_path)
    root = fixture["root"]
    assert isinstance(root, Path)
    execution = dict(fixture["execution_report"])
    execution["fixture_only"] = True
    _write_json(fixture["execution_path"], execution)

    report = run_stage20_wp4_audit(
        root,
        isolation_manifest=fixture["isolation_path"],
        execution_report=fixture["execution_path"],
    )

    assert report["status"] == "wp4_real_rollback_blocked"
    assert report["actual_rollback_verified"] is False
    assert "execution_report_is_fixture" in report["blocking_findings"]
    assert not (root / DEFAULT_OUTPUT_DIR_REL / VERIFICATION_NAME).exists()


def test_wp4_rejects_isolation_that_reuses_production_port(tmp_path: Path) -> None:
    fixture = _verified_project(tmp_path)
    root = fixture["root"]
    assert isinstance(root, Path)
    isolation = json.loads(fixture["isolation_path"].read_text(encoding="utf-8"))
    isolation["ports"]["agent_api"] = 8090
    _write_json(fixture["isolation_path"], isolation)
    execution = dict(fixture["execution_report"])
    environment = dict(execution["environment"])
    environment["isolation_manifest_sha256"] = _sha256(
        fixture["isolation_path"].read_bytes()
    )
    execution["environment"] = environment
    _write_json(fixture["execution_path"], execution)

    report = run_stage20_wp4_audit(
        root,
        isolation_manifest=fixture["isolation_path"],
        execution_report=fixture["execution_path"],
    )

    assert report["status"] == "wp4_real_rollback_blocked"
    assert "isolation_ports_overlap_production" in report["blocking_findings"]


def test_wp4_refuses_to_overwrite_existing_outputs_without_flag(tmp_path: Path) -> None:
    root = _init_project(tmp_path)
    head = _commit_all(root, "initial")
    _write_json(
        root / "docs/release/stage20/release_candidate_inventory.json",
        _candidate_inventory(root, git_commit=head),
    )
    run_stage20_wp4_audit(root)

    with pytest.raises(Stage20WP4RollbackError, match="stage20_wp4_output_exists"):
        run_stage20_wp4_audit(root)

    report = run_stage20_wp4_audit(root, overwrite=True)
    assert report["status"] == "wp4_real_rollback_blocked"
